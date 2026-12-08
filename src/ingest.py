"""Turn the PDFs in corpus/pdf into page-numbered passages (corpus/chunks.jsonl).

Every passage keeps the document id and the PDF page it came from, so any
answer built on it can be traced back to one page of one official document.
"""
import json
import re
import sys
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = ROOT / "corpus" / "pdf"
OUT = ROOT / "corpus" / "chunks.jsonl"
SOURCES = ROOT / "corpus" / "sources.json"

CHUNK_CHARS = 1200

# Off on purpose. Removing running headers looked like obvious cleanup, but the
# header was the only text on each page naming its document ("NIST SP 800-227"),
# and without it keyword search found the right page less often: hit@8 fell from
# 0.852 to 0.778 and the full system from 25/27 to 22/27. See README.
STRIP_HEADERS = False
OVERLAP = 200


def clean(text):
    text = text.replace("­", "")              # soft hyphens
    text = re.sub(r"-\n(\w)", r"\1", text)          # words split across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    # NIST sets algorithm names in small capitals, which the PDF text layer
    # returns letter-spaced: "K YBER", "F ALCON", "SPHINCS +". Rejoin them.
    # "A" and "I" are left alone (articles: "A KEM"), and so is a letter after
    # a slash, because "PQ/T KEM" is a real term.
    text = re.sub(r"(?<![/\w])([B-HJ-Z]) ([A-Z]{2,})(?![a-z])", r"\1\2", text)
    text = re.sub(r"\b([A-Z]{3,}) \+(?=[\s.,;:)]|$)", r"\1+", text)
    return text.strip()


def split(text, size=CHUNK_CHARS, overlap=OVERLAP):
    """Windows of about `size` characters, cut at whitespace, overlapping by `overlap`."""
    if len(text) <= size:
        return [text] if text else []
    pieces, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(" ", start + size // 2, end)
            end = cut if cut > start else end
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [p for p in pieces if p]


def chunk_pdf(path):
    doc = path.stem
    pages = [clean(p.extract_text() or "") for p in PdfReader(str(path)).pages]
    if STRIP_HEADERS:
        pages = strip_boilerplate(pages)
    for page_no, text in enumerate(pages, start=1):
        for i, piece in enumerate(split(text)):
            yield {"id": f"{doc}:p{page_no}:{i}", "doc": doc, "page": page_no, "text": piece}


PAGE_NUMBER = re.compile(r"^(\d{1,4}|[ivxlc]{1,6})$", re.I)


def _line_key(line):
    # Exact match only. Treating all digits as equal looked tidy but deleted
    # content lines that differ only by a number, such as table rows.
    return line.strip().lower()


def _drop_page_number(lines):
    # A bare number is a page number only at the very top or bottom of a page.
    if lines and PAGE_NUMBER.match(lines[-1].strip()):
        lines = lines[:-1]
    if lines and PAGE_NUMBER.match(lines[0].strip()):
        lines = lines[1:]
    return lines


def strip_boilerplate(pages, share=0.4, min_pages=5):
    """Drop lines that repeat on at least `share` of a document's pages.

    Running headers and footers ("NIST IR 8547 Transition to Post-Quantum ...")
    otherwise make every page look relevant to any question that names the
    document, and push the page that holds the answer out of the results.
    """
    if len(pages) < min_pages:
        return pages
    # Page numbers are judged on the original page, before headers are removed,
    # so a number from the middle of a page is never promoted to "first line".
    pages = ["\n".join(_drop_page_number(text.split("\n"))) for text in pages]
    counts = {}
    for text in pages:
        for key in {_line_key(l) for l in text.split("\n") if l.strip()}:
            counts[key] = counts.get(key, 0) + 1
    repeated = {k for k, n in counts.items() if n >= share * len(pages)}
    out = []
    for text in pages:
        out.append("\n".join(l for l in text.split("\n") if _line_key(l) not in repeated))
    return out


def main():
    titles = json.loads(SOURCES.read_text())
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    missing = [p.stem for p in pdfs if p.stem not in titles]
    if missing:
        sys.exit(f"no entry in sources.json for: {missing}")
    n = 0
    with OUT.open("w") as f:
        for pdf in pdfs:
            for chunk in chunk_pdf(pdf):
                f.write(json.dumps(chunk) + "\n")
                n += 1
    print(f"{n} passages from {len(pdfs)} documents -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
