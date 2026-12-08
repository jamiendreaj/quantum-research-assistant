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
OVERLAP = 200


def clean(text):
    text = text.replace("­", "")              # soft hyphens
    text = re.sub(r"-\n(\w)", r"\1", text)          # words split across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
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
    for page_no, page in enumerate(PdfReader(str(path)).pages, start=1):
        for i, piece in enumerate(split(clean(page.extract_text() or ""))):
            yield {"id": f"{doc}:p{page_no}:{i}", "doc": doc, "page": page_no, "text": piece}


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
