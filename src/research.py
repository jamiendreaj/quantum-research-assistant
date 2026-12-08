"""Floor 2: compare what different documents say about one question.

Retrieval for a single answer tends to return the most similar passages, which
often all come from one document. A comparison needs every side, so this
searches the whole corpus first, then searches again inside each document that
showed up, and gives Claude the best passages from each one.
"""
import llm
from answer import NOT_FOUND, request_for, status_of, verify

SYSTEM = (
    "You compare what several official post-quantum cryptography documents say about one question. "
    "Each document is one page excerpt; its title names the publication and page. "
    "Use only the documents provided and cite them for every factual statement. "
    "State plainly where the documents agree and where they differ, naming each document. "
    "If a later document changes what an earlier one said, say what changed. "
    f"If the documents do not address the question, reply with exactly: {NOT_FOUND}. "
    "Keep the report under 200 words."
)


def gather(question, retriever, docs=4, per_doc=3, first_pass=16):
    seen = []
    for hit in retriever.search(question, first_pass):
        if hit["doc"] not in seen:
            seen.append(hit["doc"])
    passages = []
    for doc in seen[:docs]:
        passages.extend(retriever.search(question, per_doc, doc=doc))
    return passages


def research(question, retriever, offline=False):
    passages = gather(question, retriever)
    response = llm.create(request_for(question, passages, system=SYSTEM), offline=offline)
    text, supported, rejected = verify(response, passages)
    return {
        "question": question,
        "status": status_of(text, supported, response.get("stop_reason")),
        "report": text,
        "documents_cited": sorted({c["doc"] for c in supported}),
        "citations": supported,
        "rejected_citations": rejected,
        "passages": [p["id"] for p in passages],
    }
