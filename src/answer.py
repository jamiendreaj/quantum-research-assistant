"""Floor 1: answer a question from the documents, with exact quotes, or say it is not there.

Claude reads the retrieved passages as citable documents. Its answer is then
checked by plain code, not by the model: every quotation must appear word for
word in the passage it claims to come from. A quotation that does not is
dropped, and an answer left with no supported quotation is not trusted.
"""
import re

import llm

NOT_FOUND = "NOT IN SOURCES"

SYSTEM = (
    "You answer questions about post-quantum cryptography using only the documents provided. "
    "Each document is one page excerpt from an official NIST, NSA or CISA publication. "
    "Cite the documents for every factual statement. Do not use outside knowledge. "
    f"If the documents do not contain the answer, reply with exactly: {NOT_FOUND}. "
    "Answer in at most four sentences."
)


def _documents(passages):
    return [
        {
            "type": "document",
            "source": {"type": "text", "media_type": "text/plain", "data": p["text"]},
            "title": f"{p['doc']} page {p['page']}",
            "citations": {"enabled": True},
        }
        for p in passages
    ]


def request_for(question, passages, system=SYSTEM):
    return {
        "model": llm.MODEL,
        "max_tokens": 4000,
        "system": system,
        "messages": [{
            "role": "user",
            "content": _documents(passages) + [{"type": "text", "text": question}],
        }],
    }


def _norm(text):
    return re.sub(r"\s+", " ", text).strip()


def verify(response, passages):
    """Split the response into text, supported quotes and rejected quotes."""
    text, supported, rejected = [], [], []
    for block in response.get("content", []):
        if block.get("type") != "text":
            continue
        text.append(block["text"])
        for cite in block.get("citations") or []:
            idx = cite.get("document_index")
            quote = cite.get("cited_text", "")
            source = passages[idx] if isinstance(idx, int) and 0 <= idx < len(passages) else None
            entry = {"quote": _norm(quote)}
            if source and _norm(quote) and _norm(quote) in _norm(source["text"]):
                entry.update(doc=source["doc"], page=source["page"])
                supported.append(entry)
            else:
                rejected.append(entry)
    return _norm("".join(text)), supported, rejected


def status_of(answer, supported, stop_reason):
    if stop_reason == "refusal":
        return "refused"
    if NOT_FOUND in answer:
        return "abstained"
    return "answered" if supported else "ungrounded"


def answer(question, retriever, k=8, offline=False):
    passages = retriever.search(question, k)
    response = llm.create(request_for(question, passages), offline=offline)
    text, supported, rejected = verify(response, passages)
    return {
        "question": question,
        "status": status_of(text, supported, response.get("stop_reason")),
        "answer": text,
        "citations": supported,
        "rejected_citations": rejected,
        "passages": [p["id"] for p in passages],
    }
