"""
Retrieval evaluation on FinanceBench questions. No LLM needed, runs in seconds to a few minutes.

Run from the project root:
    python evaluate.py hybrid_ctx                       -> a preset from RUNS below
    python evaluate.py my_run faiss_store_bge hybrid    -> any run name, index folder, retrieval kind
Writes results/<run name>.json so runs can be compared with compare.py.

A "hit" means a retrieved chunk came from the right document AND the right page.
Page numbers are 0-based on both sides (PyPDFLoader "page" and FinanceBench "evidence_page_num").
"""
import json
import os
import sys
import time
from collections import defaultdict

from src.finance_filings_assistant.retrievers import get_retriever

# run name -> (index folder, retrieval kind: None, 'rerank', 'bm25' or 'hybrid')
RUNS = {
    "vector_only": ("faiss_store", None),
    "vector_ctx": ("faiss_store_ctx", None),
    "vector_ctx_rerank": ("faiss_store_ctx", "rerank"),
    "bm25_ctx": ("faiss_store_ctx", "bm25"),
    "hybrid_ctx": ("faiss_store_ctx", "hybrid"),
    "vector_bge": ("faiss_store_bge", None),
    "hybrid_bge": ("faiss_store_bge", "hybrid"),
    "vector_bgebase": ("faiss_store_bgebase", None),
    "hybrid_bgebase": ("faiss_store_bgebase", "hybrid"),
    "vector_qwen3": ("faiss_store_qwen3", None),
    "hybrid_qwen3": ("faiss_store_qwen3", "hybrid"),
}
QUESTIONS_PATH = "data/questions_filtered.jsonl"
MAX_K = 50                          # search deep once, then score at smaller k
KS = (1, 3, 5, 10, 20, 50)


def load_questions(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def gold_pairs(row):
    return {(e["doc_name"], e["evidence_page_num"]) for e in row["evidence"]}


def score_question(row, results):
    gold = gold_pairs(row)
    gold_docs = {d for d, _ in gold}
    found = [(r["metadata"]["doc_name"], r["metadata"]["page"]) for r in results if r["metadata"]]

    first_rank = next((i + 1 for i, p in enumerate(found) if p in gold), None)
    first_doc_rank = next((i + 1 for i, (d, _) in enumerate(found) if d in gold_docs), None)
    return {
        "id": row.get("financebench_id"),
        "question_type": row["question_type"],
        "first_page_rank": first_rank,          # None means not in the top MAX_K
        "first_doc_rank": first_doc_rank,
        "any_page_hit": {k: any(p in gold for p in found[:k]) for k in KS},
        "all_pages_hit": {k: gold <= set(found[:k]) for k in KS},
        "doc_hit": {k: any(d in gold_docs for d, _ in found[:k]) for k in KS},
    }


def summarize(scored, latencies):
    n = len(scored)
    summary = {"n": n}
    for k in KS:
        summary[f"page_hit@{k}"] = sum(s["any_page_hit"][k] for s in scored) / n
        summary[f"all_pages@{k}"] = sum(s["all_pages_hit"][k] for s in scored) / n
        summary[f"doc_hit@{k}"] = sum(s["doc_hit"][k] for s in scored) / n
    summary["mrr"] = sum(1 / s["first_page_rank"] for s in scored if s["first_page_rank"]) / n
    summary["avg_latency_ms"] = sum(latencies) / n
    return summary


def print_summary(name, s):
    print(f"\n{name} (n={s['n']})")
    for k in KS:
        print(f"  page hit@{k:<2}: {s[f'page_hit@{k}']:.1%}   doc hit@{k:<2}: {s[f'doc_hit@{k}']:.1%}   all-pages@{k:<2}: {s[f'all_pages@{k}']:.1%}")
    print(f"  MRR: {s['mrr']:.3f}   avg latency: {s['avg_latency_ms']:.0f} ms")


def run(store, questions, run_name):
    scored, latencies = [], []
    for row in questions:
        t0 = time.perf_counter()
        results = store.query(row["question"], top_k=MAX_K, verbose=False)
        latencies.append((time.perf_counter() - t0) * 1000)
        scored.append(score_question(row, results))

    overall = summarize(scored, latencies)
    print_summary(f"{run_name}: ALL QUESTIONS", overall)

    by_type = defaultdict(list)
    by_type_lat = defaultdict(list)
    for s, lat in zip(scored, latencies):
        by_type[s["question_type"]].append(s)
        by_type_lat[s["question_type"]].append(lat)
    type_summaries = {}
    for qtype, items in by_type.items():
        type_summaries[qtype] = summarize(items, by_type_lat[qtype])
        print_summary(f"{run_name}: {qtype}", type_summaries[qtype])

    os.makedirs("results", exist_ok=True)
    out_path = os.path.join("results", f"{run_name}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"run": run_name, "overall": overall, "by_type": type_summaries, "per_question": scored}, f, indent=2)
    print(f"\nSaved {out_path}")

    misses = [s for s in scored if not s["any_page_hit"][10]]
    print(f"\nQuestions with no correct page in the top 10: {len(misses)} of {len(scored)}")
    for s in misses[:10]:
        print(f"  {s['id']} ({s['question_type']}): first correct page rank = {s['first_page_rank']}")
    return overall


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "vector_ctx"
    if name in RUNS:
        folder, kind = RUNS[name]
    elif len(sys.argv) >= 3:
        folder = sys.argv[2]
        kind = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "none" else None
    else:
        raise SystemExit(f"Unknown run '{name}'. Use a preset {list(RUNS)} or: python evaluate.py <name> <folder> [kind]")
    store = get_retriever(folder, kind)
    run(store, load_questions(QUESTIONS_PATH), name)