"""Sentence encoders. The paper uses SentenceBERT (all-MiniLM-L6-v2, 384-d).
HashEmbedder is a dependency-free stand-in used only for offline tests."""
from __future__ import annotations

import hashlib
import re

import numpy as np

SBERT_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class HashEmbedder:
    name = "hash"
    dim = 384

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for r, t in enumerate(texts):
            for tok in re.findall(r"[a-z0-9]+", (t or "").lower()):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                out[r, h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
            n = np.linalg.norm(out[r])
            if n > 0:
                out[r] /= n
        return out


class SBERTEmbedder:
    name = "sbert"
    dim = 384

    def __init__(self, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer  # pip install sentence-transformers
        self.model = SentenceTransformer(SBERT_NAME, device=device)

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(list(texts), batch_size=64, convert_to_numpy=True,
                                 show_progress_bar=False).astype(np.float32)


class CachedEmbedder:
    """Remembers vectors of texts already encoded (each utterance is encoded once)."""

    def __init__(self, base):
        self.base, self.name, self.dim = base, base.name, base.dim
        self.cache: dict[str, np.ndarray] = {}

    def encode(self, texts: list[str]) -> np.ndarray:
        todo = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if todo:
            for t, v in zip(todo, self.base.encode(todo)):
                self.cache[t] = v
        return np.stack([self.cache[t] for t in texts]) if texts else np.zeros((0, self.dim), np.float32)


def make_embedder(name: str, device: str = "cpu") -> CachedEmbedder:
    if name == "sbert":
        return CachedEmbedder(SBERTEmbedder(device))
    if name == "hash":
        return CachedEmbedder(HashEmbedder())
    raise ValueError(name)
