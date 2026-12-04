"""Index vectoriel minimal (NumPy, similarité cosinus).

Volontairement simple et transparent : pour quelques milliers de chunks, une recherche
exacte en NumPy suffit. L'interface `search` permet de brancher pgvector, Qdrant ou Chroma
sans toucher au reste de l'application.
"""
import math
import re
import unicodedata
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

import numpy as np

from .ingest import Chunk


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...


class FastEmbedder:
    """Embeddings locaux (ONNX, CPU) : aucun coût, aucune donnée envoyée à un tiers."""

    def __init__(self, model_name: str):
        from fastembed import TextEmbedding
        self._model = TextEmbedding(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.array(list(self._model.embed(texts)), dtype=np.float32)


STOPWORDS = set("""le la les un une des de du d l et ou en a au aux est sont pour par sur dans
mon ma mes ton ta tes son sa ses je tu il elle on nous vous ils qui que quoi quel quelle ce cet cette
y ne pas plus avec sans si me m se s j ai suis avoir etre""".split())


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return [w for w in re.findall(r"[a-z0-9]+", text) if w not in STOPWORDS and len(w) > 1]


class BM25:
    """BM25 (recherche lexicale) : excellent sur les termes exacts (« franchise », « pare-brise »)."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.tf = [Counter(tokenize(d)) for d in docs]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.len) / max(len(self.len), 1)
        df = Counter(w for c in self.tf for w in c)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(len(self.tf), dtype=np.float32)
        for i, (tf, dl) in enumerate(zip(self.tf, self.len)):
            for w in q:
                if w in tf:
                    f = tf[w]
                    out[i] += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avg))
        return out


def _rrf(*rankings: np.ndarray, k: int = 60) -> np.ndarray:
    """Reciprocal Rank Fusion : combine plusieurs classements sans calibrer leurs scores."""
    fused = np.zeros(len(rankings[0]), dtype=np.float32)
    for scores in rankings:
        ranks = np.empty(len(scores), dtype=np.int64)
        ranks[np.argsort(-scores)] = np.arange(1, len(scores) + 1)
        fused += 1.0 / (k + ranks)
    return fused


def _normalize(m: np.ndarray) -> np.ndarray:
    return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-12, None)


class VectorStore:
    """Recherche hybride : sémantique (embeddings) + lexicale (BM25), fusionnées par RRF."""

    def __init__(self, embedder: Embedder | None, mode: str = "hybrid"):
        self.embedder, self.mode = embedder, mode if embedder else "bm25"
        self.chunks: list[Chunk] = []
        self.matrix = np.zeros((0, 0), dtype=np.float32)
        self.bm25: BM25 | None = None

    def build(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.bm25 = BM25([c.text for c in chunks])
        if self.embedder:
            self.matrix = _normalize(self.embedder.embed([c.text for c in chunks]))

    def save(self, path: Path) -> None:
        np.savez(path, matrix=self.matrix,
                 chunks=np.array([asdict(c) for c in self.chunks], dtype=object))

    def load(self, path: Path) -> None:
        data = np.load(path, allow_pickle=True)
        self.matrix = data["matrix"]
        self.chunks = [Chunk(**c) for c in data["chunks"]]
        self.bm25 = BM25([c.text for c in self.chunks])

    def search(self, query: str, k: int = 4, doc: str | None = None) -> list[tuple[Chunk, float]]:
        lexical = self.bm25.scores(query)
        if self.mode == "bm25":
            scores = lexical
        else:
            dense = self.matrix @ _normalize(self.embedder.embed([query]))[0]
            scores = dense if self.mode == "dense" else _rrf(dense, lexical)
        order = np.argsort(-scores)
        results = [(self.chunks[i], float(scores[i])) for i in order
                   if doc is None or self.chunks[i].doc == doc]
        return results[:k]

    @property
    def documents(self) -> list[str]:
        return sorted({c.doc for c in self.chunks})
