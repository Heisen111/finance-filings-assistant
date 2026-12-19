# Evaluation Summary (Aggregate Results Only)

This file summarizes aggregate metrics only. Question text, answer keys, and per-question model responses are excluded to respect the noncommercial FinanceBench dataset license.

All page numbers in the underlying evaluation are 0-based (`PyPDFLoader` `page` and FinanceBench `evidence_page_num`). Retrieval and citation metrics use a **strict page match** (right document name and right 0-based page).

## 1. Retrieval Evaluation (`n=42`)

| Run | Index | Method | doc hit@1 | page hit@1 | page hit@3 | page hit@5 | page hit@10 | page hit@20 | page hit@50 | MRR | Avg latency (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vector_only` | `faiss_store` | MiniLM, raw chunks | 61.9% | 4.8% | 19.0% | 23.8% | 38.1% | - | - | 0.151 | 13 |
| `vector_ctx` | `faiss_store_ctx` | MiniLM + context prefix | 90.5% | 9.5% | 33.3% | 35.7% | 45.2% | 73.8% | 85.7% | 0.230 | 13 |
| `vector_ctx_rerank` | `faiss_store_ctx` | MiniLM + prefix + cross-encoder (`pool=50`) | 85.7% | 11.9% | 31.0% | 38.1% | 50.0% | 69.0% | 85.7% | 0.257 | 3066 |
| `bm25_ctx` | `faiss_store_ctx` | BM25 only | 33.3% | 2.4% | 4.8% | 7.1% | 16.7% | 21.4% | 28.6% | 0.057 | 92 |
| `hybrid_ctx` | `faiss_store_ctx` | MiniLM + BM25 (RRF, `pool=50`) | 76.2% | 9.5% | 19.0% | 19.0% | 40.5% | 52.4% | 78.6% | 0.178 | 166 |
| `vector_bge` | `faiss_store_bge` | BGE-small + context prefix (final) | 83.3% | 16.7% | 28.6% | 35.7% | 47.6% | 54.8% | 61.9% | 0.256 | 80 |
| `hybrid_bge` | `faiss_store_bge` | BGE-small + BM25 (RRF, `pool=50`) | 83.3% | 7.1% | 23.8% | 28.6% | 40.5% | 50.0% | 64.3% | 0.181 | 186 |

`-` means `vector_only` was run before `hit@20` and `hit@50` were added to `evaluate.py`.

## 2. End-to-End Answer Evaluation (`n=42`, `top_k=10`)

LLM: Groq `openai/gpt-oss-120b` (`temperature=0`), graded by the same model as LLM judge.

| Metric | `faiss_store_ctx` (MiniLM) | `faiss_store_bge` (BGE-small, final) |
|---|---:|---:|
| Answer accuracy | 50.0% | 47.6% |
| Refusal rate | 38.1% | 33.3% |
| Confident-wrong rate | 16.7% | 23.8% |
| Citation accuracy (strict page match) | 31.0% | 38.1% |
| Correct and cited right | 28.6% | 31.0% |
| Gold page retrieved (top 10) | 45.2% | 47.6% |
| Avg latency (s) | 20.2 | 20.5 |
| Avg input tokens / question | 2646 | 2751 |
| Avg output tokens / question | 480 | 419 |

Note: `refused` and `correct` overlap by 2 questions in each run because refusal is detected with a text regex on phrases such as "could not find", and two answers opened by noting a missing figure before still answering the question in a way the judge marked `CORRECT`.

### Breakdown by Question Type

| Question type | `n` | `faiss_store_ctx` accuracy | `faiss_store_bge` accuracy | `faiss_store_bge` refused | `faiss_store_bge` confident-wrong | `faiss_store_bge` citation accuracy | `faiss_store_bge` gold page retrieved |
|---|---:|---:|---:|---:|---:|---:|---:|
| `domain-relevant` | 28 | 57.1% | 50.0% | 35.7% | 21.4% | 35.7% | 46.4% |
| `novel-generated` | 8 | 50.0% | 62.5% | 12.5% | 25.0% | 50.0% | 62.5% |
| `metrics-generated` | 6 | 16.7% | 16.7% | 50.0% | 33.3% | 33.3% | 33.3% |

## 3. Judge Hand-Check (`n=20`)

- Human agreement with LLM judge (`python evaluate_answers.py --agreement`): **19 of 20 (95%)**
- One disagreement (`financebench_id_00723`): judge marked `CORRECT`, human label marked `INCORRECT`.
