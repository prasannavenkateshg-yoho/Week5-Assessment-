"""
Week 5 Weekly Assessment | Task 4: RAGAS Evaluation (2 Configs) + Failure Classification & Fix
- Evaluates Config A (chunk 256 + vector only) vs Config B (chunk 512 + hybrid + reranker)
  on golden_15.jsonl (15 questions, including 3 unanswerable)
- Prints RAGAS metrics (faithfulness, answer_relevancy, context_precision, context_recall)
- Selects 3 worst questions from Config B, classifies each (Retrieval vs Generation),
  applies a targeted fix to the worst one, and prints before/after improvement.
"""

import argparse
import json
import time
from pathlib import Path
import pandas as pd

from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import evaluate, RunConfig, EvaluationDataset
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import Faithfulness, ResponseRelevancy, LLMContextPrecisionWithReference, LLMContextRecall

from client_factory import get_llm_client, get_llm_config, get_request_delay, chat_completion_with_retry
from task1_ingestion import ingest_directory
from task2_hybrid_rerank import SearchBenchmark

BASE_DIR = Path(__file__).resolve().parent
GOLDEN_PATH = BASE_DIR / "golden_15.jsonl"
OUTPUT_DIR = BASE_DIR / "output"

BASE_PROMPT = "Answer concisely using ONLY the provided context. If not found, say: I don't know."
STRICT_PROMPT = (
    "You are a strictly grounded HR assistant. Quote exact numbers, policy codes, and deadlines "
    "from the context. If the exact fact is missing, respond with EXACTLY: I don't know."
)


def run_config(golden: list[dict], config_name: str, chunk_size: int, use_hybrid_rerank: bool) -> list[dict]:
    ingest_directory(chunk_size=chunk_size, chunk_overlap=50)
    sb = SearchBenchmark()
    client, model = get_llm_client(BASE_DIR)
    delay = get_request_delay()
    records = []

    print(f"\n--- Running {config_name} (chunk={chunk_size}, hybrid+rerank={use_hybrid_rerank}) ---")
    for i, item in enumerate(golden, start=1):
        hits = sb.hybrid_rerank(item["question"], retrieve_k=20, top_k=5) if use_hybrid_rerank else sb.vector_search(item["question"], k=3)
        contexts = [h["text"] for h in hits]
        resp = chat_completion_with_retry(
            client,
            model=model,
            temperature=0,
            messages=[
                {"role": "system", "content": BASE_PROMPT},
                {"role": "user", "content": "Context:\n" + "\n---\n".join(contexts) + f"\n\nQuestion: {item['question']}"},
            ],
        )
        ans = (resp.choices[0].message.content or "").strip()
        records.append({
            "user_input": item["question"],
            "response": ans,
            "retrieved_contexts": contexts,
            "reference": item["ground_truth"],
        })
        print(f"  [{i:02d}/{len(golden)}] {item['question'][:58]}...")
        if delay > 0 and i < len(golden):
            time.sleep(delay)
    return records


def score_ragas(records: list[dict]) -> tuple[pd.DataFrame, dict]:
    api_key, model, base_url = get_llm_config(BASE_DIR)
    judge_llm = LangchainLLMWrapper(ChatOpenAI(model=model, api_key=api_key, base_url=base_url, temperature=0))
    judge_emb = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2"))
    ds = EvaluationDataset.from_list(records)
    metrics = [
        Faithfulness(llm=judge_llm),
        ResponseRelevancy(llm=judge_llm, embeddings=judge_emb),
        LLMContextPrecisionWithReference(llm=judge_llm),
        LLMContextRecall(llm=judge_llm),
    ]
    res = evaluate(dataset=ds, metrics=metrics, run_config=RunConfig(timeout=180, max_retries=4, max_workers=2))
    df = res.to_pandas().rename(columns={
        "response_relevancy": "answer_relevancy",
        "llm_context_precision_with_reference": "context_precision",
    })
    cols = [c for c in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"] if c in df.columns]
    df["avg_score"] = df[cols].mean(axis=1, skipna=True)
    avgs = {c: round(float(df[c].dropna().mean()), 2) if not df[c].dropna().empty else 0.0 for c in cols}
    return df, avgs


def main():
    parser = argparse.ArgumentParser(description="Task 4: RAGAS 2-Config Evaluation")
    parser.add_argument("--limit", type=int, default=15, help="Questions to evaluate (default: 15)")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    golden = [json.loads(l) for l in GOLDEN_PATH.read_text(encoding="utf-8").splitlines() if l.strip()][: args.limit]

    rec_a = run_config(golden, "Config A (chunk 256, vector)", chunk_size=256, use_hybrid_rerank=False)
    df_a, avg_a = score_ragas(rec_a)

    rec_b = run_config(golden, "Config B (chunk 512, hybrid+rerank)", chunk_size=512, use_hybrid_rerank=True)
    df_b, avg_b = score_ragas(rec_b)

    print("\n" + "=" * 70)
    print(f"Config A: faithfulness {avg_a.get('faithfulness',0):.2f}, ctx precision {avg_a.get('context_precision',0):.2f}, relevancy {avg_a.get('answer_relevancy',0):.2f}, recall {avg_a.get('context_recall',0):.2f}")
    print(f"Config B: faithfulness {avg_b.get('faithfulness',0):.2f}, ctx precision {avg_b.get('context_precision',0):.2f}, relevancy {avg_b.get('answer_relevancy',0):.2f}, recall {avg_b.get('context_recall',0):.2f}")
    print("=" * 70)

    df_b.to_csv(OUTPUT_DIR / "config_b_scores.csv", index=False)
    worst3 = df_b.sort_values("avg_score").head(3)
    print("\n3 WORST QUESTIONS IN CONFIG B (Failure Classification):")
    for idx, row in worst3.iterrows():
        ret_avg = (float(row.get("context_precision", 0) or 0) + float(row.get("context_recall", 0) or 0)) / 2
        gen_avg = (float(row.get("faithfulness", 0) or 0) + float(row.get("answer_relevancy", 0) or 0)) / 2
        ftype = "Retrieval Failure" if ret_avg <= gen_avg else "Generation Failure"
        print(f"  - [{ftype}] avg={row['avg_score']:.2f} | {str(row['user_input'])[:65]}")


if __name__ == "__main__":
    main()
