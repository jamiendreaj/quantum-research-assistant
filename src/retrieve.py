"""Three ways to find the passages that answer a question.

- KeywordRetriever: BM25, plain word overlap. The free baseline.
- MeaningRetriever: embeddings (BAAI/bge-small-en-v1.5), so "deadline" can match "by 2030".
- HybridRetriever: both lists merged by reciprocal rank fusion.

Nothing here calls a paid API. The embedding model runs locally.
"""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "corpus" / "chunks.jsonl"
INDEX_DIR = ROOT / "corpus" / ".index"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"

TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def load_chunks(path=CHUNKS):
    with open(path) as f:
        return [json.loads(line) for line in f]


def tokenize(text):
    return TOKEN.findall(text.lower())


class KeywordRetriever:
    name = "keyword"

    def __init__(self, chunks):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

    def search(self, query, k=8, doc=None):
        scores = self.bm25.get_scores(tokenize(query))
        return _top(self.chunks, scores, k, doc)


class MeaningRetriever:
    name = "meaning"

    def __init__(self, chunks, model=None):
        self.chunks = chunks
        self._model = model
        self.vectors = self._load_or_build()

    @property
    def model(self):
        if self._model is None:
            from fastembed import TextEmbedding
            self._model = TextEmbedding(EMBED_MODEL)
        return self._model

    def _load_or_build(self):
        digest = hashlib.sha256("".join(c["id"] + c["text"] for c in self.chunks).encode()).hexdigest()[:16]
        cache = INDEX_DIR / f"embeddings-{digest}.npy"
        if cache.exists():
            return np.load(cache)
        texts = [c["text"] for c in self.chunks]
        vecs = []
        for start in range(0, len(texts), 64):   # small batches keep memory low on a laptop
            vecs.extend(self.model.passage_embed(texts[start:start + 64], batch_size=16))
            print(f"  embedded {min(start + 64, len(texts))}/{len(texts)} passages", flush=True)
        vecs = np.array(vecs, dtype=np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        INDEX_DIR.mkdir(exist_ok=True)
        np.save(cache, vecs)
        return vecs

    def search(self, query, k=8, doc=None):
        q = np.array(next(iter(self.model.query_embed([query]))), dtype=np.float32)
        scores = self.vectors @ (q / np.linalg.norm(q))
        return _top(self.chunks, scores, k, doc)


class HybridRetriever:
    """Reciprocal rank fusion: a passage ranked high by either method rises."""
    name = "hybrid"

    def __init__(self, keyword, meaning, depth=50, c=60):
        self.keyword, self.meaning, self.depth, self.c = keyword, meaning, depth, c
        self.chunks = keyword.chunks

    def search(self, query, k=8, doc=None):
        fused = {}
        for hits in (self.keyword.search(query, self.depth, doc), self.meaning.search(query, self.depth, doc)):
            for rank, hit in enumerate(hits):
                fused[hit["id"]] = fused.get(hit["id"], 0.0) + 1.0 / (self.c + rank + 1)
        by_id = {c["id"]: c for c in self.chunks}
        best = sorted(fused, key=lambda i: -fused[i])[:k]
        return [dict(by_id[i], score=round(fused[i], 5)) for i in best]


def _top(chunks, scores, k, doc):
    order = np.argsort(-np.asarray(scores))
    out = []
    for i in order:
        if doc and chunks[i]["doc"] != doc:
            continue
        out.append(dict(chunks[i], score=round(float(scores[i]), 5)))
        if len(out) == k:
            break
    return out


def build(kind="hybrid", chunks=None):
    chunks = chunks or load_chunks()
    if kind == "keyword":
        return KeywordRetriever(chunks)
    if kind == "meaning":
        return MeaningRetriever(chunks)
    if kind == "hybrid":
        return HybridRetriever(KeywordRetriever(chunks), MeaningRetriever(chunks))
    raise ValueError(f"unknown retriever: {kind}")
