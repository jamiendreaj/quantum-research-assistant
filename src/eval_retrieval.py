"""Grade the three retrievers against the hand-written answer key. Free: no model calls.

A question counts as found at k if any of its gold pages is in the top k passages.
A comparison question also reports whether every gold *document* was reached,
because a comparison built from one side of the disagreement is not a comparison.
"""
import json
import sys
from pathlib import Path

from retrieve import build, load_chunks

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "eval" / "questions.jsonl"
OUT = ROOT / "results" / "retrieval.json"
KS = (1, 3, 5, 8)


def load_questions():
    with open(QUESTIONS) as f:
        return [json.loads(line) for line in f]


def gold_hit(hits, gold):
    pages = {(d, p) for d, p in gold}
    return any((h["doc"], h["page"]) in pages for h in hits)


def all_docs_reached(hits, gold):
    return {d for d, _ in gold} <= {h["doc"] for h in hits}


def grade(retriever, questions, k_max=max(KS)):
    rows = []
    for q in questions:
        if not q["gold"]:
            continue
        hits = retriever.search(q["question"], k_max)
        row = {"id": q["id"], "kind": q["kind"]}
        for k in KS:
            row[f"hit@{k}"] = gold_hit(hits[:k], q["gold"])
        if q["kind"] == "compare":
            row["all_docs@8"] = all_docs_reached(hits, q["gold"])
        rows.append(row)
    summary = {f"hit@{k}": round(sum(r[f"hit@{k}"] for r in rows) / len(rows), 3) for k in KS}
    compare = [r for r in rows if "all_docs@8" in r]
    if compare:
        summary["compare_all_docs@8"] = f"{sum(r['all_docs@8'] for r in compare)}/{len(compare)}"
    return summary, rows


def main():
    chunks, questions = load_chunks(), load_questions()
    report = {}
    for kind in ("keyword", "meaning", "hybrid"):
        summary, rows = grade(build(kind, chunks), questions)
        report[kind] = {"summary": summary, "misses@5": [r["id"] for r in rows if not r["hit@5"]]}
        print(f"{kind:8s} {summary}  misses@5={report[kind]['misses@5']}")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
