# quantum-research-assistant

Ask the post-quantum standards a question and get an answer you can check:
every sentence quoted from an official NIST or CISA document, with the page,
or a plain "not in sources" when the documents do not say.

In December 2026 the NSA told organisations to move faster to post-quantum
cryptography. The documents that say what to move to, and by when, run to
hundreds of pages across nine publications, and they do not always agree with
each other. The 2024 draft of NIST IR 8547 and its 2026 final give different
timelines for the same algorithms. This reads them so you can ask.

```
$ python src/ask.py "Under the final NIST IR 8547, when is ECDSA deprecated and when is it disallowed?"

[answered]

Under the final NIST IR 8547, ECDSA is deprecated after 2030 and disallowed after 2035. [...]

Quotes, each checked word for word against the page:
  - NIST IR 8547, Transition to Post-Quantum Cryptography Standards (final, October 2026), page 22
      "Digital Signature Algorithm Family Parameters Transition ECDSA [FIPS186] ≥ 112 bits of classical
       security strength Deprecated after 2030 Disallowed after 2035 [...]"
  - NIST IR 8547, Transition to Post-Quantum Cryptography Standards (final, October 2026), page 22
      "NIST will instead deprecate all quantumvulnerable digital signature algorithms after 2030 and
       disallow their use under NIST standards and guidelines after 2035."
```

Asked with `--compare` how the timeline for 128-bit-and-stronger ECDSA changed
between the 2024 draft and the 2026 final, it quotes both tables, says the
final added a "deprecated after 2030" step where the draft only had "disallowed
after 2035", declines to claim a change for RSA because the draft excerpt has
no RSA row, and notices on its own that a 2025 NIST paper (CSWP 39) still
describes an older plan.

It is not legal or compliance advice, and it does not invent or assess
cryptography. It reports what the published standards say and where they say it.

## How it works

**Floor 1, answers.** The question is matched against 1,177 page-numbered
passages. Claude (Haiku 5.5) reads the best eight as citable documents and must
cite them for every statement, or reply `NOT IN SOURCES`.

**The check that decides what is trusted.** Plain code, not the model, then
compares every quotation with the passage it claims to come from. A quotation
that is not there word for word is dropped. An answer left with no verified
quotation is labelled *ungrounded* and not presented as an answer.

**Floor 2, comparisons** (`--compare`). Search for one answer tends to return
the most similar passages, which are often all from one document, and a
comparison built from one side is not a comparison. Floor 2 searches the whole
corpus, then searches again inside each of the five documents that came up, and
asks Claude to say where they agree, where they differ, and what changed.

**Three ways to search**, measured against each other:

| | What it matches | Cost |
|---|---|---|
| keyword (BM25) | the exact words | free |
| meaning (embeddings, BAAI/bge-small-en-v1.5) | similar meaning | free, runs locally |
| hybrid | both lists merged (reciprocal rank fusion) | free |

## The documents

Nine US government publications, all public domain, listed with their source
URLs in [`corpus/sources.json`](corpus/sources.json): NIST IR 8547 final
(October 2026) and its November 2024 draft, FIPS 203, 204 and 205, NIST IR 8413
(the third-round report), NIST SP 800-227, NIST CSWP 39, and the 2023
CISA/NSA/NIST Quantum-Readiness factsheet.

## Results

Graded against 33 questions written by hand from the documents
([`eval/questions.jsonl`](eval/questions.jsonl)): 24 with one answer, 3 that
need two documents compared, and 6 traps whose answer is in none of them.
The answer key was written by reading the pages, never by running the system,
and a test checks that every page the key cites really contains the facts it
requires.

**Finding the right page** (does a page from the answer key appear in the top *k*):

| | top 1 | top 3 | top 5 | top 8 |
|---|---|---|---|---|
| keyword | 48% | 59% | 74% | **85%** |
| meaning (embeddings) | 26% | 37% | 44% | 59% |
| hybrid | 37% | **67%** | **78%** | 78% |

27 questions have an answer page. For the 3 comparisons, every document
needed was reached in the top 8 for 2 of 3 with each method.

**The whole system:**

| | keyword search | hybrid search |
|---|---|---|
| answerable questions correct | 25 / 27 | 25 / 27 |
| traps answered anyway (made up) | **0 / 6** | **0 / 6** |
| quotes dropped by the check | 0 | 0 |

Total spent on every run in this repository, including the ones before the
fixes below: **$0.11**. Responses are cached in `results/llm-cache/`, so
the tests and CI replay them and never spend anything.

### What the numbers say

**The embeddings did worst.** The method everyone reaches for first found the
right page least often. These documents are dense with exact identifiers
(ML-KEM-768, FIPS 203, SP 800-56A), and matching the exact words beats matching
the general meaning. Nobody would know that without measuring it on their own
documents.

**It never answered a trap.** Asked about Cloudflare's December announcement,
browser support, or the cost of the federal migration, none of which the
documents cover, it said so every time.

**The misses are search misses, not model misses.** The one question both
versions get wrong asks which signature algorithms NIST chose in its
third-round report. "Selected for standardization" appears on dozens of pages
of that 102-page report, and neither search method puts the one page with the
list (page 4) in its top eight. Given only the wrong pages, the keyword version
says NOT IN SOURCES and the hybrid version names the one algorithm it can see,
which the grader rightly marks wrong. No model, however large, can quote a page
search never handed it. The keyword version also
misses one comparison, and the hybrid version one other.

## What went wrong on the way, and what caught it

1. **My answer key had a mistake.** Question 9 expected "security category 5"
   for AES-256, but the page only shows a table cell, `AES-256 256 bits 5`. The
   test that checks the key against the documents caught it on its first run.
2. **The PDFs garble algorithm names.** NIST sets them in small capitals, and the
   text comes out letter-spaced: `K YBER` (50 times), `F ALCON` (27), `SPHINCS +`
   (35). Fixed, with a guard so that real terms like `A KEM` and `PQ/T KEM` are
   left alone.
3. **Removing page headers made it worse, and that is the lesson worth keeping.**
   Every page repeats its document's title, so I removed repeated headers
   before indexing, which looked like obvious cleanup. Keyword search then
   found the right page less often (85% to 78% in the top eight) and the full
   system fell from 25/27 to 22/27. The header was the only text on each page
   naming its document: a question about "NIST SP 800-227" had been matching
   pages because their header said "NIST SP 800-227". The remover is still in
   [`src/ingest.py`](src/ingest.py), switched off, with the numbers beside it.
4. **Writing that remover produced two bugs of its own, both caught by tests.**
   The first treated all numbers as equal to ignore page numbers, so table rows
   that differ only by a number looked like a repeated header and were deleted.
   The second threw away a number from the middle of a page once the header
   above it was gone, mistaking it for a page number.

Fix 2 was a real flaw that did not change the score. Fix 3 was a mistake that
did, and measuring is the only reason I know.

## What this does not show

- **33 questions is a small test**, and I looked at its failures while fixing
  the code. There is no held-out set, so treat these numbers as a measured
  starting point, not a general accuracy figure. I stopped tuning after one
  round of fixes for that reason.
- The grader checks that required facts appear in the answer. It does not judge
  whether the rest of the answer is well written.
- Only Claude Haiku 5.5 was tested. A larger model might answer the misses; it
  cannot answer a question whose page search did not find.

## Running it

```
python -m venv .venv && .venv/bin/pip install -r requirements.txt
python src/ingest.py                       # PDFs -> corpus/chunks.jsonl (already committed)
python src/eval_retrieval.py               # free: grades the three search methods
python -m pytest tests/ -q                 # offline, no key needed

export ANTHROPIC_ENV_FILE=/path/to/.env    # or ANTHROPIC_API_KEY
python src/ask.py "When must federal systems adopt PQC for key establishment?"
python src/ask.py --compare "How did the RSA timeline change between the draft and the final IR 8547?"
python src/eval_answers.py --retriever keyword
```

A spend cap of $2 is enforced from recorded spend (`QRA_SPEND_CAP` to change it).
The first `meaning` or `hybrid` search builds the embedding index locally, which
takes a while on a laptop.

## License

Code: MIT. The documents in `corpus/pdf/` are works of the US government and in
the public domain.
