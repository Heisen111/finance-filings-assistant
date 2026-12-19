
# Finance Filings Assistant

Question answering over SEC 10-K filings with 0-based page citations, evaluated on a 42-question subset of FinanceBench across 16 PDFs.

### Key Results (Final System: `faiss_store_bge`, `top_k=10`)

- **Retrieval (`n=42`, strict page match):** `page hit@1` 16.7%, `page hit@5` 35.7%, `page hit@10` 47.6%, MRR 0.256, 80 ms average query time
- **End-to-end answers (`n=42`, Groq `openai/gpt-oss-120b`):** 47.6% answer accuracy, 33.3% refused, 23.8% confident-wrong
- **Citations (strict page match):** 38.1% citation accuracy, 31.0% correct and cited right, 47.6% gold page retrieved in top 10
- **Judge hand-check (`n=20`):** 19 of 20 (95%) agreement between human labels and the LLM judge

---

## 1. What It Does and Why

Financial analysts often spend time hunting through 200-page SEC 10-K filings to find a single footnote, segment breakdown, or income-statement line item. This project indexes local 10-K PDFs into a FAISS vector store, retrieves the most relevant chunks for a question, and asks an LLM to answer using only that retrieved context while citing the exact document name and 0-based page number (or stating that it cannot find the answer).

> **Demo** : <img width="1816" height="530" alt="finance-filings-assistant demo" src="https://github.com/user-attachments/assets/def458f1-6a74-4379-a272-a868b60fe8e5" />

---



## 2. How It Works

```mermaid
flowchart LR
    PDFs["16 SEC 10-K PDFs"] --> Loader["PyPDFLoader (0-based page)"]
    Loader --> Chunker["1000-char chunks, 200 overlap (11,031 chunks)"]
    Chunker --> Prefix["Context prefix: file, page, page title"]
    Prefix --> Embed["BAAI/bge-small-en-v1.5 (normalized)"]
    Embed --> FAISS["FAISS IndexFlatL2 + metadata.pkl + config.json"]
    Query["User Question"] --> QEmbed["BGE query prefix + embedding"]
    QEmbed --> FAISS
    FAISS --> TopK["Top 10 chunks"]
    TopK --> LLM["Groq openai/gpt-oss-120b (temp=0)"]
    LLM --> Out["Answer + (DOC_NAME, p. X) citation"]
```

1. `data_loader.py` loads all PDFs in `data/pdfs/` using `PyPDFLoader` (preserving 0-based page numbers), and `embedding.py` splits them with `RecursiveCharacterTextSplitter` into 1,000-character chunks with 200 characters of overlap (`11,031` chunks total).
2. `context.py` prepends each chunk with its document name, 0-based page number, and the first few non-empty lines of that page (up to 150 characters, skipping "table of contents") so isolated table fragments retain their document and section identity.
3. `vectorestore.py` encodes the chunks with normalized `BAAI/bge-small-en-v1.5` embeddings and saves a `faiss.IndexFlatL2` index, chunk metadata (`metadata.pkl`), and index settings (`config.json`).
4. At query time, `vectorestore.py` prepends the BGE query instruction prefix, `retrievers.py` returns the top 10 chunks, and `search.py` passes them to Groq (`openai/gpt-oss-120b`, `temperature=0`) with a prompt requiring strict context grounding and `(DOC_NAME, p. X)` citations.
5. `evaluate.py` measures retrieval quality using strict page match (both the document name and 0-based page number must match FinanceBench evidence), while `evaluate_answers.py` scores end-to-end answers against the answer key using an LLM judge.

---

## 3. Data

This project is evaluated on a 42-question subset of the 150 open-source questions in [FinanceBench](https://github.com/patronus-ai/financebench), filtered by `filter_questions.py` to match the 16 SEC 10-K filings placed in `data/pdfs/`:

- `3M_2022_10K.pdf`
- `AES_2022_10K.pdf`
- `AMAZON_2015_10K.pdf` through `AMAZON_2022_10K.pdf` (8 filings)
- `AMCOR_2023_10K.pdf`
- `AMD_2022_10K.pdf`
- `AMERICANEXPRESS_2022_10K.pdf`
- `BESTBUY_2023_10K.pdf`
- `BOEING_2022_10K.pdf`
- `PEPSICO_2022_10K.pdf`




Because FinanceBench is distributed under a noncommercial license, neither the PDFs nor the dataset JSONL files (nor raw answer outputs containing question text or answer keys) are included in this repository. Download `financebench_open_source.jsonl` and the 16 PDFs directly from the [FinanceBench repository](https://github.com/patronus-ai/financebench) and place them in `data/` and `data/pdfs/` before running `filter_questions.py`. Aggregate evaluation numbers are stored in [results/SUMMARY.md](results/SUMMARY.md).

---

## 4. Results

Page numbers are 0-based everywhere (`PyPDFLoader` `page` and FinanceBench `evidence_page_num`). All page-hit and citation metrics use a **strict page match**: a hit or correct citation requires both the exact document name and the exact 0-based evidence page.

### (a) Retrieval Experiments (`n=42`)

| Run | Index & Retrieval | doc hit@1 | page hit@1 | page hit@5 | page hit@10 | page hit@20 | page hit@50 | MRR | Avg latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vector_only` | MiniLM, no context prefix | 61.9% | 4.8% | 23.8% | 38.1% | - | - | 0.151 | 13 ms |
| `vector_ctx` | MiniLM + context prefix | 90.5% | 9.5% | 35.7% | 45.2% | 73.8% | 85.7% | 0.230 | 13 ms |
| `vector_ctx_rerank` | MiniLM + prefix + cross-encoder (`ms-marco-MiniLM-L-6-v2`, `pool=50`) | 85.7% | 11.9% | 38.1% | 50.0% | 69.0% | 85.7% | 0.257 | 3066 ms |
| `bm25_ctx` | BM25 keyword search (`BM25Okapi`) | 33.3% | 2.4% | 7.1% | 16.7% | 21.4% | 28.6% | 0.057 | 92 ms |
| `hybrid_ctx` | MiniLM + BM25 (RRF, `pool=50`, `rrf_k=60`) | 76.2% | 9.5% | 19.0% | 40.5% | 52.4% | 78.6% | 0.178 | 166 ms |
| `vector_bge` (final) | `BAAI/bge-small-en-v1.5` (normalized) + context prefix | 83.3% | 16.7% | 35.7% | 47.6% | 54.8% | 61.9% | 0.256 | 80 ms |
| `hybrid_bge` | BGE-small + BM25 (RRF, `pool=50`, `rrf_k=60`) | 83.3% | 7.1% | 28.6% | 40.5% | 50.0% | 64.3% | 0.181 | 186 ms |

`-` means `vector_only` was saved before `hit@20` and `hit@50` were added to `evaluate.py`. `Qwen/Qwen3-Embedding-0.6B` was not tested because this machine had no CUDA GPU (`torch.cuda.is_available() == False`) and CPU embedding was too slow.

### (b) Answer-Level Evaluation (`n=42`, `top_k=10`)

Both runs pass the top 10 chunks to Groq `openai/gpt-oss-120b` (`temperature=0`), and the same model acts as the LLM judge comparing the system answer to the FinanceBench answer key.

| Metric | `faiss_store_ctx` (`all-MiniLM-L6-v2`) | `faiss_store_bge` (`BAAI/bge-small-en-v1.5`, final) |
|---|---:|---:|
| Answer accuracy | 50.0% | 47.6% |
| Refused ("cannot find") | 38.1% | 33.3% |
| Confident-wrong | 16.7% | 23.8% |
| Citation accuracy (strict page match) | 31.0% | 38.1% |
| Correct and cited right | 28.6% | 31.0% |
| Gold page retrieved (top 10) | 45.2% | 47.6% |
| Avg latency per question | 20.2 s | 20.5 s |
| Avg tokens (input / output) | 2646 / 480 | 2751 / 419 |

The `refused` and `correct` rates overlap by 2 questions in each run because the refusal detector is a regex on phrases like "could not find", and two answers opened by noting a missing figure before still answering the question correctly according to the judge.

**Human judge check (`n=20`):** I labeled 20 random rows from `faiss_store_ctx` by hand in `results/grader_check.csv`, and the LLM judge agreed on **19 of 20 (95%)**. The single disagreement (`financebench_id_00723`) was marked `CORRECT` by the judge and `INCORRECT` by me because the answer opened by saying it could not find operating-margin figures before hedging that operating margin may not be informative for American Express.

### (c) By Question Type (`n=42`, `top_k=10`)

| Question type | `n` | `faiss_store_ctx` accuracy | `faiss_store_bge` accuracy | `faiss_store_bge` refused | `faiss_store_bge` confident-wrong | `faiss_store_bge` citation accuracy | `faiss_store_bge` gold page retrieved |
|---|---:|---:|---:|---:|---:|---:|---:|
| `domain-relevant` | 28 | 57.1% | 50.0% | 35.7% | 21.4% | 35.7% | 46.4% |
| `novel-generated` | 8 | 50.0% | 62.5% | 12.5% | 25.0% | 50.0% | 62.5% |
| `metrics-generated` | 6 | 16.7% | 16.7% | 50.0% | 33.3% | 33.3% | 33.3% |

### (d) Cost and Latency

Across all 42 questions, the final `faiss_store_bge` run averaged **2,751 input tokens** and **419 output tokens** per answered question (compared to **2,646 input** and **480 output** tokens for `faiss_store_ctx`), excluding the extra judge call per question. Exact dollar costs are not estimated here (use Groq's current pricing page with the token counts above).

**Latency caveat:** The ~20 s per-question average (`20.2 s` on `faiss_store_ctx`, `20.5 s` on `faiss_store_bge`) was measured on Groq's free tier, where the first questions took about 2 s (`1.86 s` and `2.57 s` on `faiss_store_ctx`; `3.84 s` and `2.07 s` on `faiss_store_bge`) before later questions slowed down, so rate limiting and retry backoffs probably inflated the average; this is unverified.

Full aggregate tables are in [results/SUMMARY.md](results/SUMMARY.md).

---

## 5. What Worked and What Did Not

- **Context prefix helped clearly:** Prefixing each chunk with file name, 0-based page, and page header raised `doc hit@1` from 61.9% to 90.5%, `page hit@5` from 23.8% to 35.7%, and MRR from 0.151 to 0.230.
- **Cross-encoder reranking gave no real gain for the latency cost:** Reranking the top 50 candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2` edged out `vector_bge` on `page hit@10` (50.0% vs 47.6%) and matched its MRR (0.257 vs 0.256), but added ~3 seconds per query (`3066 ms` vs `80 ms`).
- **BM25 alone was weak:** Keyword search reached only 7.1% `page hit@5` and 0.057 MRR because financial terms and fiscal years ("revenue", "operating income", "2022") appear across dozens of pages in each 10-K.
- **Hybrid search performed worse than plain vector search:** Merging BM25 and vector rankings with Reciprocal Rank Fusion hurt both indexes (`19.0%` vs `35.7%` `page hit@5` on `ctx`; `28.6%` vs `35.7%` on `bge`) because noisy BM25 ranks pushed down vector hits.
- **`bge-small` vs `MiniLM` was effectively a tie at the answer level:** `vector_bge` improved `page hit@1` (16.7% vs 9.5%), `gold page retrieved` at top 10 (47.6% vs 45.2%), and `correct and cited right` (31.0% vs 28.6%), while `faiss_store_ctx` scored one question higher on raw accuracy (50.0% vs 47.6%) with fewer confident-wrong answers (16.7% vs 23.8%).

---

## 6. Limitations

- Evaluated on 42 of 150 FinanceBench questions across 16 filings, not the full benchmark.
- Retrieval and citation scoring use strict 0-based page matching: retrieving an adjacent page or another valid page not listed in FinanceBench's evidence counts as a miss.
- Per-type sample sizes are small (`n=28`, `n=8`, `n=6`).
- Every experiment is a single run with no confidence intervals.
- Answer grading uses an LLM judge (`openai/gpt-oss-120b`, the same model generating the answers unless `GROQ_GRADER_MODEL` is set), spot-checked on 20 rows rather than all 42.
- Results are not comparable to published FinanceBench numbers because the indexed corpus here is much smaller (16 PDFs rather than the full set of benchmark filings).

---

## 7. Run It Yourself

Requires Python `>=3.14` (see `.python-version`) and [`uv`](https://docs.astral.sh/uv/).

1. **Install dependencies**

   ```powershell
   uv sync
   ```

   *(Or with pip: `pip install -r requirements.txt`.)*

2. **Configure environment variables**

   Create a `.env` file in the project root:

   ```env
   GROQ_API_KEY=your_groq_api_key
   GROQ_MODEL=openai/gpt-oss-120b
   # Optional: grade with a separate model in evaluate_answers.py
   # GROQ_GRADER_MODEL=your_grader_model
   ```

3. **Add data and filter questions**

   Place the 16 PDFs in `data/pdfs/` and `financebench_open_source.jsonl` in `data/`, then run:

   ```powershell
   python filter_questions.py
   ```

4. **Build the vector index**

   ```powershell
   python build_index.py bge
   ```

   *(Also supports `bgebase` for `BAAI/bge-base-en-v1.5` and `qwen3` for `Qwen/Qwen3-Embedding-0.6B`.)*

5. **Ask questions**

   ```powershell
   python app.py --store faiss_store_bge
   python app.py "What was Amazon's FY2019 net income?" --store faiss_store_bge
   ```

   Optional retrieval modes: `--retrieval hybrid`, `--retrieval bm25`, or `--retrieval rerank`.

6. **Run evaluations**

   ```powershell
   # Retrieval only (fast, no LLM calls)
   python evaluate.py vector_bge
   python evaluate.py bm25_ctx
   python evaluate.py hybrid_bge
   python compare.py vector_ctx hybrid_ctx vector_bge hybrid_bge

   # End-to-end answers + LLM judge (resumable, calls Groq)
   python evaluate_answers.py faiss_store_bge none 10

   # After filling in my_verdict in results/grader_check.csv
   python evaluate_answers.py --agreement
   ```

---

## 8. Repo Layout

```text
finance-filings-assistant/
├── app.py                              # CLI to ask a question against a saved index (top_k=10)
├── build_index.py                      # Build a FAISS index (bge, bgebase, qwen3) with context prefixes
├── compare.py                          # Print side-by-side retrieval comparison tables from results/*.json
├── evaluate.py                         # Retrieval-only evaluation (strict 0-based page match, MRR)
├── evaluate_answers.py                 # End-to-end answer + citation + LLM-judge evaluation & --agreement
├── filter_questions.py                 # Filter FinanceBench JSONL to match PDFs in data/pdfs/
├── pyproject.toml                      # Project metadata and dependencies (uv)
├── requirements.txt                    # Pip requirements list
├── uv.lock                             # Locked dependency graph
├── .python-version                     # Python version (3.14)
├── results/
│   ├── SUMMARY.md                      # Aggregate metrics only (safe to publish)
│   ├── vector_only.json                # Aggregate retrieval metrics (no question/answer text)
│   ├── vector_ctx.json
│   ├── vector_ctx_rerank.json
│   ├── bm25_ctx.json
│   ├── hybrid_ctx.json
│   ├── vector_bge.json
│   └── hybrid_bge.json
└── src/
    └── finance_filings_assistant/
        ├── __init__.py
        ├── context.py                  # Add file, 0-based page, and page-title prefix to chunks
        ├── data_loader.py              # Load PDFs with PyPDFLoader
        ├── embedding.py                # Split documents into 1000-char chunks (200 overlap)
        ├── hybrid.py                   # BM25Okapi keyword search and Reciprocal Rank Fusion
        ├── rerank.py                   # Cross-encoder reranker (ms-marco-MiniLM-L-6-v2, pool=50)
        ├── retrievers.py               # Factory returning vector, rerank, bm25, or hybrid retriever
        ├── search.py                   # RAGSearch prompt + Groq ChatGroq answer generation
        └── vectorestore.py             # FaissVectorStore build/save/load/query + config.json
```

---

## 9. What I Would Do Next

- **Query decomposition:** Break multi-part financial questions into targeted sub-queries when answers span multiple statements (for example, assessing whether 3M is capital-intensive requires CapEx, revenue, fixed assets, total assets, and ROA across separate pages).
- **Better table handling:** Plain `PyPDFLoader` text extraction with fixed 1,000-character splitting breaks multi-column financial tables; table-aware parsing or keeping full statement pages intact should reduce missing numbers and refusals.
- **Test a larger embedding model on a GPU:** Run `Qwen/Qwen3-Embedding-0.6B` (`python build_index.py qwen3`) once CUDA PyTorch is configured on the RTX 3050.
- **Evaluate on all 150 FinanceBench questions:** Download the full benchmark PDF set so results are measured across the complete open-source suite rather than a 16-filing subset.
