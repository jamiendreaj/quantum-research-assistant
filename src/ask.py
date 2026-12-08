"""Ask the documents a question from the command line.

    python src/ask.py "When is ECDSA disallowed?"
    python src/ask.py --compare "How did the RSA timeline change between the draft and the final IR 8547?"
"""
import argparse
import json
import sys
from pathlib import Path

from answer import answer
from research import research
from retrieve import build

SOURCES = json.loads((Path(__file__).resolve().parent.parent / "corpus" / "sources.json").read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("question")
    p.add_argument("--compare", action="store_true", help="compare what each document says")
    p.add_argument("--retriever", default="keyword", choices=["keyword", "meaning", "hybrid"])
    p.add_argument("--offline", action="store_true", help="cached answers only; never call the API")
    args = p.parse_args()

    retriever = build(args.retriever)
    result = (research if args.compare else answer)(args.question, retriever, offline=args.offline)
    body = result.get("report") or result.get("answer")

    print(f"\n[{result['status']}]\n\n{body}\n")
    if result["citations"]:
        print("Quotes, each checked word for word against the page:")
        for c in result["citations"]:
            print(f"  - {SOURCES[c['doc']]['title']}, page {c['page']}\n      \"{c['quote'][:200]}\"")
    if result["rejected_citations"]:
        print(f"\n{len(result['rejected_citations'])} quote(s) dropped: not found in the page they cited.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
