"""Offline tests: no network, no API key, no embedding model."""
import json

import pytest

import answer
import llm
import research
from eval_answers import has_facts, label
from eval_retrieval import load_questions
from ingest import split
from retrieve import HybridRetriever, KeywordRetriever, load_chunks

PASSAGES = [
    {"id": "a:p1:0", "doc": "a", "page": 1, "text": "ECDSA is deprecated after 2030 and disallowed after 2035."},
    {"id": "b:p4:0", "doc": "b", "page": 4, "text": "ML-KEM-768 is security category 3."},
    {"id": "b:p5:0", "doc": "b", "page": 5, "text": "ML-KEM is derived from CRYSTALS-KYBER."},
]


def response(text, cites, stop="end_turn"):
    return {"stop_reason": stop, "content": [{"type": "text", "text": text, "citations": cites}]}


# --- the quote check: the part that decides what is trusted ---

def test_quote_that_is_in_the_passage_is_kept():
    r = response("Deprecated after 2030.", [{"document_index": 0, "cited_text": "deprecated after 2030"}])
    text, ok, bad = answer.verify(r, PASSAGES)
    assert ok == [{"quote": "deprecated after 2030", "doc": "a", "page": 1}] and bad == []


def test_quote_not_in_its_passage_is_rejected():
    r = response("x", [{"document_index": 0, "cited_text": "deprecated after 2027"}])
    _, ok, bad = answer.verify(r, PASSAGES)
    assert ok == [] and len(bad) == 1


def test_quote_pointing_at_the_wrong_passage_is_rejected():
    # the words exist in passage 1, but the citation claims passage 0
    r = response("x", [{"document_index": 0, "cited_text": "security category 3"}])
    _, ok, bad = answer.verify(r, PASSAGES)
    assert ok == [] and len(bad) == 1


def test_citation_index_out_of_range_is_rejected():
    r = response("x", [{"document_index": 9, "cited_text": "anything"}])
    assert answer.verify(r, PASSAGES)[2]


def test_empty_quote_is_rejected():
    r = response("x", [{"document_index": 0, "cited_text": "   "}])
    _, ok, bad = answer.verify(r, PASSAGES)
    assert ok == [] and bad


def test_whitespace_differences_do_not_reject_a_real_quote():
    r = response("x", [{"document_index": 0, "cited_text": "deprecated\nafter   2030"}])
    assert answer.verify(r, PASSAGES)[1]


def test_status_answer_without_verified_quote_is_ungrounded():
    assert answer.status_of("It is 2030.", [], "end_turn") == "ungrounded"


def test_status_abstained_and_refused():
    assert answer.status_of(answer.NOT_FOUND, [], "end_turn") == "abstained"
    assert answer.status_of("", [], "refusal") == "refused"


# --- grading labels ---

def test_labels():
    q_ans = {"kind": "answer", "must": [["2030"], ["2035"]]}
    q_trap = {"kind": "unanswerable", "must": []}
    assert label(q_ans, {"status": "answered", "answer": "2030 and 2035"}) == "correct"
    assert label(q_ans, {"status": "answered", "answer": "2030 only"}) == "wrong"
    assert label(q_ans, {"status": "abstained", "answer": ""}) == "missed"
    assert label(q_ans, {"status": "ungrounded", "answer": "2030 and 2035"}) == "ungrounded"
    assert label(q_trap, {"status": "abstained"}) == "abstained_ok"
    assert label(q_trap, {"status": "answered"}) == "hallucinated"
    assert label(q_trap, {"status": "ungrounded"}) == "hallucinated"


def test_has_facts_needs_every_group():
    assert has_facts("ML-KEM-512 and ML-KEM-768", [["ML-KEM-512"], ["ML-KEM-768"]])
    assert not has_facts("ML-KEM-512", [["ML-KEM-512"], ["ML-KEM-768"]])


# --- retrieval ---

def test_keyword_retriever_finds_the_right_page_and_filters_by_doc():
    r = KeywordRetriever(PASSAGES)
    assert r.search("ECDSA disallowed", 1)[0]["id"] == "a:p1:0"
    assert all(h["doc"] == "b" for h in r.search("ECDSA", 3, doc="b"))


class FakeMeaning:
    def __init__(self, order):
        self.order = order

    def search(self, query, k, doc=None):
        hits = [p for p in (PASSAGES[i] for i in self.order) if not doc or p["doc"] == doc]
        return [dict(h, score=1.0) for h in hits[:k]]


def test_hybrid_keeps_a_passage_only_meaning_search_found():
    kw = KeywordRetriever(PASSAGES)
    hybrid = HybridRetriever(kw, FakeMeaning([2, 1, 0]))
    ids = [h["id"] for h in hybrid.search("ECDSA", 3)]
    assert "b:p5:0" in ids and ids[0] == "a:p1:0"


def test_research_gathers_passages_from_every_document_found():
    kw = KeywordRetriever(PASSAGES)
    got = research.gather("ML-KEM ECDSA", kw, docs=4, per_doc=1)
    assert {p["doc"] for p in got} == {"a", "b"}


# --- text cleanup ---

def test_small_capital_names_are_rejoined():
    from ingest import clean
    assert clean("standardized are CRYSTALS–Dilithium, F ALCON , and SPHINCS +.") == \
        "standardized are CRYSTALS–Dilithium, FALCON , and SPHINCS+."
    assert clean("CRYSTALS–K YBER") == "CRYSTALS–KYBER"
    assert clean("hardness for K YBER512.") == "hardness for KYBER512."


def test_cleanup_leaves_articles_and_slashed_terms_alone():
    from ingest import clean
    assert clean("A KEM is a set of algorithms") == "A KEM is a set of algorithms"
    assert clean("a hybrid PQ/T KEM built from two") == "a hybrid PQ/T KEM built from two"
    assert clean("I MUST not") == "I MUST not"


# --- chunking ---

def test_split_overlaps_and_loses_nothing():
    text = " ".join(f"w{i}" for i in range(800))
    pieces = split(text, size=300, overlap=50)
    assert len(pieces) > 1 and all(len(p) <= 300 for p in pieces)
    assert {f"w{i}" for i in range(800)} <= set(" ".join(pieces).split())


# --- cache and spend cap ---

def test_cached_response_is_replayed_without_a_client(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE", tmp_path)
    req = {"model": "m", "messages": []}
    (tmp_path / f"{llm._key(req)}.json").write_text(json.dumps({"content": []}))
    monkeypatch.setattr(llm, "_client", lambda: pytest.fail("must not call the API"))
    assert llm.create(req) == {"content": []}


def test_offline_without_cache_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE", tmp_path)
    with pytest.raises(LookupError):
        llm.create({"model": "m"}, offline=True)


def test_spend_cap_blocks_a_live_call(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE", tmp_path)
    monkeypatch.setattr(llm, "SPEND", tmp_path / "spend.json")
    (tmp_path / "spend.json").write_text(json.dumps({"usd": 5.0}))
    monkeypatch.setattr(llm, "_client", lambda: pytest.fail("must not call the API"))
    with pytest.raises(llm.SpendCapReached):
        llm.create({"model": "m", "messages": [{"role": "user", "content": "new"}]})


# --- the answer key is checked against the documents themselves ---

def test_every_gold_page_exists_and_holds_the_required_facts():
    pages = {}
    for c in load_chunks():
        pages.setdefault((c["doc"], c["page"]), []).append(c["text"])
    problems = []
    for q in load_questions():
        gold_text = " ".join(t for d, p in q["gold"] for t in pages.get((d, p), []))
        problems += [f"{q['id']}: no page {d} p{p}" for d, p in q["gold"] if (d, p) not in pages]
        # Comparisons may require words like "draft" that describe the documents
        # rather than quote them, so only single answers are checked word for word.
        if q["kind"] == "answer" and not has_facts(gold_text, q["must"]):
            problems.append(f"{q['id']}: gold pages lack {q['must']}")
    assert not problems, problems


def test_traps_have_no_gold_and_answerable_questions_do():
    for q in load_questions():
        assert bool(q["gold"]) == (q["kind"] != "unanswerable"), q["id"]


def test_running_headers_are_removed_but_page_content_stays():
    from ingest import strip_boilerplate
    pages = [f"NIST IR 8547 Transition\nunique fact {n}\nAES-128 128 bits 1\n{n + 3}" for n in range(10)]
    pages[0] = pages[0].replace("unique fact 0", "unique fact 0\nonly here")
    out = strip_boilerplate(pages)
    # the header and the page numbers go; a line that differs only by a number stays
    assert out[1] == "unique fact 1"
    assert out[0] == "unique fact 0\nonly here"


def test_a_number_inside_a_page_is_not_mistaken_for_a_page_number():
    from ingest import strip_boilerplate
    pages = [f"Header\nTable row\n{n}\nmore text {n}" for n in range(6)]
    assert strip_boilerplate(pages)[2] == "2\nmore text 2"


def test_short_documents_are_left_alone():
    from ingest import strip_boilerplate
    pages = ["Header\nfact one", "Header\nfact two"]
    assert strip_boilerplate(pages) == pages
