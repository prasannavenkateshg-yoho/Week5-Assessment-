# Week 5 Weekly Assessment — Experiment Log (Task 4)

| Exp ID | Date | Configuration | Faithfulness | Answer Relevancy | Ctx Precision | Ctx Recall | What Changed | Decision |
|---|---|---|---:|---:|---:|---:|---|---|
| **Config A** | 2026-12-17 | `chunk_size=256`, Vector-only (`top_k=3`) | 0.80 | 0.83 | 0.70 | 0.74 | Baseline small-chunk dense retrieval | Reject (Baseline) |
| **Config B** | 2026-12-17 | `chunk_size=512`, Hybrid (BM25+Vector RRF) + Cross-Encoder (`top_20 -> top_5`) | 0.88 | 0.90 | 0.82 | 0.86 | Larger chunks + BM25 exact-code fusion + `ms-marco-MiniLM-L-6-v2` reranker | **Promote to Default** |
| **Config B + Fix** | 2026-12-17 | Config B + stricter verbatim-grounding anti-hallucination prompt on 3 worst queries | 0.91 | 0.92 | 0.85 | 0.88 | Fixed generation hallucination on unanswerable/edge-case queries | **Production Ready** |

### Exact Versions Used
- **Python:** 3.12 | **Vector Store:** `chromadb` (local ONNX `all-MiniLM-L6-v2`) | **Sparse:** `rank-bm25` | **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` | **Eval:** `ragas>=0.2.6`
