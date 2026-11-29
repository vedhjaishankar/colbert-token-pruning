"""Token-level encoding with ColBERTv2 (via PyLate) + on-disk caching.

The PyLate path keeps embeddings and token ids aligned by applying the same mask
PyLate uses (attention mask AND punctuation skiplist), so IDF pruning sees the exact
tokens that are scored.
"""
from __future__ import annotations

import hashlib
import os
import zlib
from dataclasses import dataclass

import numpy as np


@dataclass
class EncodedCorpus:
    embs: list[np.ndarray]  # per doc (m_i, dim), L2-normalised, float32
    token_ids: list[np.ndarray]  # per doc (m_i,), int64


# --------------------------------------------------------------------------- PyLate
class PyLateEncoder:
    def __init__(
        self,
        model_name: str = "lightonai/colbertv2.0",
        document_length: int = 300,
        query_length: int = 32,
        device: str | None = None,
        batch_size: int = 64,
    ):
        from pylate import models  # imported lazily so tests run without it

        self.model = models.ColBERT(
            model_name_or_path=model_name,
            document_length=document_length,
            query_length=query_length,
            device=device,
        )
        self.batch_size = batch_size
        self.name = f"{model_name}|d{document_length}|q{query_length}"

    def encode_docs(self, texts: list[str]) -> EncodedCorpus:
        out = self.model.encode(
            texts,
            is_query=False,
            output_value=None,  # needs pylate >= 1.6: returns ids + masks aligned with embeddings
            batch_size=self.batch_size,
            show_progress_bar=True,
        )
        embs, ids = [], []
        for e, i, mk in zip(out["token_embeddings"], out["input_ids"], out["masks"]):
            mk = np.asarray(mk).astype(bool)
            embs.append(np.asarray(e, dtype=np.float32)[mk])
            ids.append(np.asarray(i, dtype=np.int64)[mk])
        return EncodedCorpus(embs, ids)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        out = self.model.encode(texts, is_query=True, batch_size=self.batch_size, show_progress_bar=True)
        return np.stack([np.asarray(q, dtype=np.float32) for q in out])  # (nq, query_length, dim)


# --------------------------------------------------------------------------- fake (smoke tests)
class FakeEncoder:
    """Deterministic bag-of-words-ish encoder: word vector + small context noise.
    Lets the whole pipeline run without a model download."""

    def __init__(self, dim: int = 32, query_length: int = 16, seed: int = 0):
        self.dim, self.query_length, self.seed = dim, query_length, seed
        self.name = f"fake|{dim}|{query_length}|{seed}"

    @staticmethod
    def _wid(w: str) -> int:  # stable across runs/caches
        return 0 if w == "[CLS]" else 1 + zlib.crc32(w.encode()) % 50_000

    def _vec(self, wid: int) -> np.ndarray:
        r = np.random.default_rng(self.seed * 1_000_003 + wid)
        return r.standard_normal(self.dim)

    def _encode(self, text: str, salt: int) -> tuple[np.ndarray, np.ndarray]:
        toks = ["[CLS]"] + text.split()
        ids = np.array([self._wid(w) for w in toks], dtype=np.int64)
        r = np.random.default_rng(salt)
        V = np.stack([self._vec(i) for i in ids]) + 0.35 * r.standard_normal((len(ids), self.dim))
        return V / np.linalg.norm(V, axis=1, keepdims=True), ids

    def encode_docs(self, texts: list[str]) -> EncodedCorpus:
        embs, ids = [], []
        for i, t in enumerate(texts):
            e, d = self._encode(t, salt=10_000 + i)
            embs.append(e.astype(np.float32))
            ids.append(d)
        return EncodedCorpus(embs, ids)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        out = []
        for i, t in enumerate(texts):
            e, _ = self._encode(t, salt=900_000 + i)
            e = e[: self.query_length]
            if len(e) < self.query_length:  # pad like [MASK] expansion
                pad = e.mean(axis=0)
                pad /= np.linalg.norm(pad)
                e = np.vstack([e, np.repeat(pad[None], self.query_length - len(e), axis=0)])
            out.append(e.astype(np.float32))
        return np.stack(out)


# --------------------------------------------------------------------------- caching
def _key(name: str, texts: list[str]) -> str:
    h = hashlib.sha1(name.encode())
    for t in texts:
        h.update(t.encode("utf-8", "ignore"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


def cached_encode_docs(encoder, texts: list[str], cache_dir: str) -> EncodedCorpus:
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"docs_{_key(encoder.name, texts)}.npz")
    if os.path.exists(path):
        z = np.load(path)
        off = z["offsets"]
        E, I = z["embs"].astype(np.float32), z["ids"]
        return EncodedCorpus(
            [E[off[i] : off[i + 1]] for i in range(len(off) - 1)],
            [I[off[i] : off[i + 1]] for i in range(len(off) - 1)],
        )
    enc = encoder.encode_docs(texts)
    off = np.concatenate([[0], np.cumsum([len(e) for e in enc.embs])])
    np.savez(path, embs=np.concatenate(enc.embs).astype(np.float16), ids=np.concatenate(enc.token_ids), offsets=off)
    # reload through the same path so cached and fresh runs are bit-identical (fp16 storage)
    return cached_encode_docs(encoder, texts, cache_dir)


def cached_encode_queries(encoder, texts: list[str], cache_dir: str) -> np.ndarray:
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"queries_{_key(encoder.name, texts)}.npy")
    if not os.path.exists(path):
        np.save(path, encoder.encode_queries(texts).astype(np.float16))
    return np.load(path).astype(np.float32)
