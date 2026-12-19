"""
Compare saved runs side by side.
Run from the project root:
    python compare.py vector_only vector_ctx
Prints a markdown table to paste into your README, then shows which questions
got better or worse between the first two runs.
"""
import json
import os
import sys

ROWS = [
    ("doc hit@1", "doc_hit@1", True),
    ("doc hit@5", "doc_hit@5", True),
    ("page hit@1", "page_hit@1", True),
    ("page hit@3", "page_hit@3", True),
    ("page hit@5", "page_hit@5", True),
    ("page hit@10", "page_hit@10", True),
    ("page hit@20", "page_hit@20", True),
    ("page hit@50", "page_hit@50", True),
    ("MRR", "mrr", False),
    ("avg latency (ms)", "avg_latency_ms", False),
]


def load(name):
    with open(os.path.join("results", f"{name}.json"), encoding="utf-8") as f:
        return json.load(f)


def fmt(value, is_pct, key):
    if value is None:
        return "-"
    if is_pct:
        return f"{value:.1%}"
    return f"{value:.3f}" if key == "mrr" else f"{value:.0f}"


def main(names):
    runs = {n: load(n) for n in names}
    n_q = next(iter(runs.values()))["overall"]["n"]

    print(f"\n| Metric (n={n_q}) | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for label, key, is_pct in ROWS:
        cells = [fmt(runs[n]["overall"].get(key), is_pct, key) for n in names]
        print(f"| {label} | " + " | ".join(cells) + " |")
    print("\n('-' means that run was made before the metric was added; re-run it to fill it in.)")

    if len(names) >= 2:
        a, b = names[0], names[1]
        rank_a = {s["id"]: s["first_page_rank"] for s in runs[a]["per_question"]}
        rank_b = {s["id"]: s["first_page_rank"] for s in runs[b]["per_question"]}
        big = 10 ** 6  # None (not in top 50) counts as "very far"
        better, worse, same = [], [], 0
        for qid in rank_a:
            ra, rb = rank_a[qid] or big, rank_b.get(qid) or big
            if rb < ra:
                better.append(qid)
            elif rb > ra:
                worse.append((qid, rank_a[qid], rank_b.get(qid)))
            else:
                same += 1
        print(f"\n{b} vs {a}: {len(better)} questions ranked the right page higher, "
              f"{len(worse)} lower, {same} unchanged.")
        for qid, ra, rb in worse:
            print(f"  got worse: {qid} (rank {ra} -> {rb})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python compare.py vector_only vector_ctx")
    main(sys.argv[1:])