"""Grade the full system against the answer key. Spends money only for uncached questions.

Each answer gets one label, decided by plain code:
  correct        every required fact is present and at least one quote was verified
  wrong          answered with verified quotes, but a required fact is missing
  ungrounded     answered with no verified quote (the answer cannot be traced)
  abstained_ok   said NOT IN SOURCES to a question the documents cannot answer
  missed         said NOT IN SOURCES to a question the documents can answer
  hallucinated   answered a question the documents cannot answer
  refused        the model declined
"""
import argparse
import json
import sys
from pathlib import Path

from answer import answer
from research import research
from retrieve import build, load_chunks
from eval_retrieval import load_questions

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "answers.json"


def has_facts(text, must):
    low = text.lower()
    return all(any(alt.lower() in low for alt in group) for group in must)


def label(q, result):
    status = result["status"]
    if status == "refused":
        return "refused"
    if q["kind"] == "unanswerable":
        return "abstained_ok" if status == "abstained" else "hallucinated"
    if status == "abstained":
        return "missed"
    if status == "ungrounded":
        return "ungrounded"
    body = result.get("answer") or result.get("report") or ""
    return "correct" if has_facts(body, q["must"]) else "wrong"


def run(retriever_kind="hybrid", offline=False, only=None):
    retriever = build(retriever_kind, load_chunks())
    rows = []
    for q in load_questions():
        if only and q["id"] not in only:
            continue
        fn = research if q["kind"] == "compare" else answer
        result = fn(q["question"], retriever, offline=offline)
        rows.append({"id": q["id"], "kind": q["kind"], "label": label(q, result),
                     "rejected_quotes": len(result["rejected_citations"]), **result})
    return rows


def summarize(rows):
    counts = {}
    for r in rows:
        counts[r["label"]] = counts.get(r["label"], 0) + 1
    answerable = [r for r in rows if r["kind"] != "unanswerable"]
    traps = [r for r in rows if r["kind"] == "unanswerable"]
    return {
        "questions": len(rows),
        "labels": counts,
        "accuracy_on_answerable": f"{sum(r['label'] == 'correct' for r in answerable)}/{len(answerable)}",
        "hallucinated_on_traps": f"{sum(r['label'] == 'hallucinated' for r in traps)}/{len(traps)}",
        "quotes_rejected_by_check": sum(r["rejected_quotes"] for r in rows),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--retriever", default="hybrid", choices=["keyword", "meaning", "hybrid"])
    p.add_argument("--offline", action="store_true", help="use cached responses only; never spend")
    p.add_argument("--only", nargs="*")
    args = p.parse_args()
    rows = run(args.retriever, args.offline, set(args.only) if args.only else None)
    summary = summarize(rows)
    print(json.dumps(summary, indent=2))
    for r in rows:
        if r["label"] not in ("correct", "abstained_ok"):
            print(f"  {r['id']} {r['label']}: {(r.get('answer') or r.get('report') or '')[:160]}")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"retriever": args.retriever, "summary": summary, "rows": rows}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
