"""
End-to-end evaluation: retrieval + LLM answer, scored against the FinanceBench answer key.

Run from the project root:
    python evaluate_answers.py [index folder] [none|hybrid|bm25|rerank] [chunks for the LLM]
        -> runs all 42 questions (safe to stop and re-run, it resumes). Default: faiss_store_ctx none 10
    python evaluate_answers.py --agreement  -> after you fill in results/grader_check.csv by hand

What it measures:
  answer accuracy      an LLM judge compares the system answer with the answer key
  refusal rate         the system said it could not find the answer
  confident-wrong      it gave an answer and the judge says it is wrong (a practical hallucination proxy)
  citation accuracy    the file+page the answer cites is one of the benchmark's evidence pages
  gold page retrieved  a correct evidence page was among the chunks the LLM was given
  latency, tokens      per question (use Groq's pricing page to turn tokens into money)
"""
import csv
import json
import os
import random
import re
import sys
import time
from collections import defaultdict

from src.finance_filings_assistant.search import RAGSearch

def _arg(i, default):
    positional = [a for a in sys.argv[1:] if not a.startswith("--")]
    return positional[i] if len(positional) > i else default


# python evaluate_answers.py [index folder] [retrieval: none|hybrid|bm25|rerank] [chunks given to the LLM]
# example: python evaluate_answers.py faiss_store_bge hybrid 10
QUESTIONS_PATH = "data/questions_filtered.jsonl"
STORE_DIR = _arg(0, "faiss_store_ctx")
RETRIEVAL = _arg(1, "none")
RETRIEVAL = None if RETRIEVAL == "none" else RETRIEVAL
TOP_K = int(_arg(2, 10))        # chunks given to the LLM
RUN_NAME = f"answers_{STORE_DIR}_{RETRIEVAL or 'vector'}_top{TOP_K}"
PROGRESS_PATH = f"results/{RUN_NAME}.progress.jsonl"
SUMMARY_PATH = f"results/{RUN_NAME}.json"
CHECK_CSV = "results/grader_check.csv"
SLEEP_SECONDS = 1.0             # pause between API calls to stay under rate limits
MAX_RETRIES = 4

REFUSAL = re.compile(r"cannot find|can't find|could not find|unable to (find|determine)|not (provided|available|included) in the (provided )?context", re.I)
CITATION = re.compile(r"([A-Z0-9]+_\d{4}_10[KQ])\W{0,6}(?:pages?|pp?\.?)\s*(\d+)", re.I)

GRADER_PROMPT = """You are grading a financial question answering system.
Compare the SYSTEM ANSWER with the ANSWER KEY.
Reply CORRECT if the system answer reaches the same final result as the answer key. Numbers may differ by rounding or formatting, and extra explanation is fine. For open-ended questions, CORRECT means the conclusion and the key facts agree with the key.
Reply INCORRECT if the final result differs, is missing, or the system says it cannot find the answer.
First line: CORRECT or INCORRECT. Second line: one short reason.

QUESTION: {question}
ANSWER KEY: {key}
SYSTEM ANSWER: {answer}"""


def with_retries(fn):
    for attempt in range(MAX_RETRIES):
        try:
            return fn()
        except Exception as e:  # rate limits and network hiccups
            wait = 5 * (2 ** attempt)
            print(f"   [retry {attempt + 1}/{MAX_RETRIES}] {type(e).__name__}: {str(e)[:120]} (waiting {wait}s)")
            time.sleep(wait)
    raise RuntimeError("API call failed after retries")


def parse_verdict(text):
    t = text.strip().upper()
    if t.startswith("INCORRECT"):
        return "INCORRECT"
    if t.startswith("CORRECT"):
        return "CORRECT"
    if re.search(r"\bINCORRECT\b", t):
        return "INCORRECT"
    if re.search(r"\bCORRECT\b", t):
        return "CORRECT"
    return "UNPARSED"


def cited_pairs(answer_text):
    return {(d.upper(), int(p)) for d, p in CITATION.findall(answer_text)}


def grade(judge, row, answer_text):
    prompt = GRADER_PROMPT.format(question=row["question"], key=row["answer"], answer=answer_text)
    reply = with_retries(lambda: judge.invoke([prompt])).content
    return parse_verdict(reply), reply.strip().replace("\n", " ")[:300]


def make_judge(rag):
    model = os.getenv("GROQ_GRADER_MODEL")   # optional: grade with a different model than the one answering
    if not model:
        return rag.llm
    from langchain_groq import ChatGroq
    return ChatGroq(groq_api_key=os.getenv("GROQ_API_KEY"), model_name=model, temperature=0)


def run_all(rag, questions):
    os.makedirs("results", exist_ok=True)
    done = {}
    if os.path.exists(PROGRESS_PATH):
        with open(PROGRESS_PATH, encoding="utf-8") as f:
            done = {r["id"]: r for r in map(json.loads, f)}
        print(f"Resuming: {len(done)} questions already done.")
    judge = make_judge(rag)

    for n, row in enumerate(questions, 1):
        qid = row["financebench_id"]
        if qid in done:
            continue
        gold = {(e["doc_name"].upper(), e["evidence_page_num"]) for e in row["evidence"]}

        t0 = time.perf_counter()
        out = with_retries(lambda: rag.answer(row["question"], top_k=TOP_K))
        latency = time.perf_counter() - t0

        retrieved = {(d.upper(), p) for d, p in out["sources"]}
        cites = cited_pairs(out["answer"])
        verdict, reason = grade(judge, row, out["answer"])
        rec = {
            "id": qid, "question_type": row["question_type"], "question": row["question"],
            "answer_key": row["answer"], "system_answer": out["answer"],
            "verdict": verdict, "reason": reason,
            "refused": bool(REFUSAL.search(out["answer"])),
            "has_citation": bool(cites),
            "citation_correct": bool(cites & gold),
            "gold_page_retrieved": bool(retrieved & gold),
            "latency_s": round(latency, 2),
            "input_tokens": out.get("input_tokens"), "output_tokens": out.get("output_tokens"),
        }
        done[qid] = rec
        with open(PROGRESS_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{n}/{len(questions)}] {qid}: {verdict} | cite_ok={rec['citation_correct']} | {latency:.1f}s")
        time.sleep(SLEEP_SECONDS)
    return [done[r["financebench_id"]] for r in questions]


def summarize(records):
    n = len(records)
    pct = lambda k: sum(1 for r in records if k(r)) / n
    avg = lambda key: (lambda v: sum(v) / len(v) if v else None)([r[key] for r in records if r[key] is not None])
    return {
        "n": n,
        "answer_accuracy": pct(lambda r: r["verdict"] == "CORRECT"),
        "refusal_rate": pct(lambda r: r["refused"]),
        "confident_wrong_rate": pct(lambda r: r["verdict"] != "CORRECT" and not r["refused"]),
        "citation_accuracy": pct(lambda r: r["citation_correct"]),
        "correct_and_cited_right": pct(lambda r: r["verdict"] == "CORRECT" and r["citation_correct"]),
        "gold_page_retrieved": pct(lambda r: r["gold_page_retrieved"]),
        "avg_latency_s": avg("latency_s"),
        "avg_input_tokens": avg("input_tokens"),
        "avg_output_tokens": avg("output_tokens"),
        "unparsed_verdicts": sum(1 for r in records if r["verdict"] == "UNPARSED"),
    }


def show(title, s):
    print(f"\n{title} (n={s['n']})")
    print(f"  answer accuracy:        {s['answer_accuracy']:.1%}")
    print(f"  refused (cannot find):  {s['refusal_rate']:.1%}")
    print(f"  confident but wrong:    {s['confident_wrong_rate']:.1%}")
    print(f"  citation accuracy:      {s['citation_accuracy']:.1%}")
    print(f"  correct AND cited right:{s['correct_and_cited_right']:.1%}")
    print(f"  gold page retrieved:    {s['gold_page_retrieved']:.1%}  (top {TOP_K})")
    tok_in = s["avg_input_tokens"]
    tok_out = s["avg_output_tokens"]
    print(f"  avg latency: {s['avg_latency_s']:.1f}s | avg tokens in/out: {tok_in and round(tok_in)}/{tok_out and round(tok_out)}")
    if s["unparsed_verdicts"]:
        print(f"  WARNING: {s['unparsed_verdicts']} judge replies could not be parsed (counted as wrong)")


def write_check_csv(records, k=20):
    if os.path.exists(CHECK_CSV):
        print(f"\nKept your existing {CHECK_CSV} (it is not overwritten by later runs).")
        return
    rng = random.Random(0)
    sample = rng.sample(records, min(k, len(records)))
    with open(CHECK_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "answer_key", "system_answer", "judge_verdict", "my_verdict"])
        for r in sample:
            w.writerow([r["id"], r["question"], r["answer_key"], r["system_answer"], r["verdict"], ""])
    print(f"\nWrote {CHECK_CSV}: fill the last column with CORRECT or INCORRECT for each row yourself,")
    print("then run: python evaluate_answers.py --agreement")


def agreement():
    # utf-8-sig also reads files saved by Excel's "CSV UTF-8" option (which adds an invisible marker at the start)
    with open(CHECK_CSV, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["my_verdict"].strip()]
    if not rows:
        raise SystemExit("No my_verdict values filled in yet.")
    same = sum(1 for r in rows if r["my_verdict"].strip().upper() == r["judge_verdict"].upper())
    print(f"Judge agrees with you on {same} of {len(rows)} hand-checked answers ({same / len(rows):.0%}).")
    for r in rows:
        if r["my_verdict"].strip().upper() != r["judge_verdict"].upper():
            print(f"  disagreement: {r['id']} judge={r['judge_verdict']} you={r['my_verdict']}")


if __name__ == "__main__":
    if "--agreement" in sys.argv:
        agreement()
        raise SystemExit
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        questions = [json.loads(line) for line in f]
    rag = RAGSearch(STORE_DIR, retrieval=RETRIEVAL)
    records = run_all(rag, questions)

    overall = summarize(records)
    show("ALL QUESTIONS", overall)
    by_type = defaultdict(list)
    for r in records:
        by_type[r["question_type"]].append(r)
    type_summaries = {}
    for qtype, items in by_type.items():
        type_summaries[qtype] = summarize(items)
        show(qtype, type_summaries[qtype])

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump({"run": RUN_NAME, "top_k": TOP_K, "overall": overall, "by_type": type_summaries, "records": records}, f, indent=2)
    print(f"\nSaved {SUMMARY_PATH}")
    write_check_csv(records)