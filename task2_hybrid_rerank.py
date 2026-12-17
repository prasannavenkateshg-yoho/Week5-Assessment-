"""
Week 5 Weekly Assessment | Task 2: Hybrid Search (BM25 + Vector + RRF) & Cross-Encoder Reranking
- Builds BM25 + ChromaDB vector index over the same ingested chunks
- Implements hybrid_search with Reciprocal Rank Fusion (1 / (60 + rank))
- Adds Cross-Encoder reranker (cross-encoder/ms-marco-MiniLM-L-6-v2): retrieve top 20, keep top 5
- Tests 10 questions (exact codes like HR-204, SEC-401, FIN-112, LV-9004 + semantic questions)
- Prints Hit Rate @3 for: BM25 | Vector | Hybrid | Hybrid + Reranker
"""

import re
from pathlib import Path
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from task1_ingestion import get_collection, ingest_directory

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"

QUESTIONS_10 = [
    # Exact-code / identifier queries
    {"id": 1, "q": "HR-204", "expected": "HR-204"},
    {"id": 2, "q": "FIN-112", "expected": "FIN-112"},
    {"id": 3, "q": "BEN-305", "expected": "BEN-305"},
    {"id": 4, "q": "LV-9004", "expected": "LV-9004"},
    {"id": 5, "q": "HR-999", "expected": "HR-999"},
    # Meaning-based / semantic queries
    {"id": 6, "q": "How many days of paid vacation leave do full-time staff get?", "expected": "20 days"},
    {"id": 7, "q": "How long can new mothers and fathers take off after having a baby?", "expected": "26 weeks"},
    {"id": 8, "q": "Can a new remote hire buy an ergonomic desk chair and claim it?", "expected": "25,000"},
    {"id": 9, "q": "Who is the Cloud Security Engineer working in Bengaluru?", "expected": "Priya Nair"},
    {"id": 10, "q": "What are the required in-office days for hybrid employees?", "expected": "Tuesday through Thursday"},
]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


class SearchBenchmark:
    def __init__(self):
        col = get_collection()
        if col.count() == 0:
            ingest_directory()
            col = get_collection()
        self.collection = col
        all_data = col.get(include=["documents", "metadatas"])
        self.chunks = [
            {"id": cid, "text": doc, "meta": meta}
            for cid, doc, meta in zip(all_data["ids"], all_data["documents"], all_data["metadatas"])
        ]
        self.chunk_map = {c["id"]: c for c in self.chunks}
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def bm25_search(self, query: str, k: int = 3) -> list[dict]:
        scores = self.bm25.get_scores(tokenize(query))
        idxs = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.chunks[i] for i in idxs]

    def vector_search(self, query: str, k: int = 3) -> list[dict]:
        res = self.collection.query(query_texts=[query], n_results=min(k, len(self.chunks)))
        return [self.chunk_map[cid] for cid in res["ids"][0]]

    def hybrid_search(self, query: str, k: int = 20, bm25_weight: float = 0.5) -> list[dict]:
        pool = min(len(self.chunks), max(k, 20))
        b_hits = self.bm25_search(query, k=pool)
        v_hits = self.vector_search(query, k=pool)
        rrf: dict[str, float] = {}
        for rank, c in enumerate(b_hits, start=1):
            rrf[c["id"]] = rrf.get(c["id"], 0.0) + bm25_weight / (60 + rank)
        for rank, c in enumerate(v_hits, start=1):
            rrf[c["id"]] = rrf.get(c["id"], 0.0) + (1.0 - bm25_weight) / (60 + rank)
        top_ids = sorted(rrf.keys(), key=lambda cid: rrf[cid], reverse=True)[:k]
        return [self.chunk_map[cid] for cid in top_ids]

    def hybrid_rerank(self, query: str, retrieve_k: int = 20, top_k: int = 5) -> list[dict]:
        cands = self.hybrid_search(query, k=retrieve_k)
        scores = self.reranker.predict([(query, c["text"]) for c in cands])
        ranked = sorted(zip(cands, scores), key=lambda x: float(x[1]), reverse=True)
        return [c for c, _ in ranked[:top_k]]


def hit_at_3(results: list[dict], expected: str) -> bool:
    needle = expected.lower()
    return any(needle in r["text"].lower() for r in results[:3])


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sb = SearchBenchmark()

    counts = {"bm25": 0, "vector": 0, "hybrid": 0, "rerank": 0}
    lines = [
        "# Task 2 — Hybrid Search & Cross-Encoder Reranking Benchmark (@3)",
        "",
        "| # | Question | BM25 @3 | Vector @3 | Hybrid @3 | Hybrid+Rerank @3 |",
        "|---|---|---|---|---|---|",
    ]

    for item in QUESTIONS_10:
        b = hit_at_3(sb.bm25_search(item["q"], k=3), item["expected"])
        v = hit_at_3(sb.vector_search(item["q"], k=3), item["expected"])
        h = hit_at_3(sb.hybrid_search(item["q"], k=3), item["expected"])
        rr = hit_at_3(sb.hybrid_rerank(item["q"], retrieve_k=20, top_k=5), item["expected"])

        counts["bm25"] += int(b)
        counts["vector"] += int(v)
        counts["hybrid"] += int(h)
        counts["rerank"] += int(rr)

        lines.append(
            f"| {item['id']} | {item['q']} | {'Y' if b else 'N'} | {'Y' if v else 'N'} | {'Y' if h else 'N'} | {'Y' if rr else 'N'} |"
        )

    summary = (
        f"Hit rate @3: BM25 {counts['bm25']}/10 | Vector {counts['vector']}/10 | "
        f"Hybrid {counts['hybrid']}/10 | Hybrid+Rerank {counts['rerank']}/10"
    )
    lines.extend(["", f"**{summary}**"])
    report = "\n".join(lines) + "\n"
    (OUTPUT_DIR / "task2_hybrid_rerank_report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
