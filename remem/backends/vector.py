"""Baseline A: naive flat vector retrieval (exact cosine over every stored fact)."""

from __future__ import annotations

import heapq
import time
from typing import Any

import numpy as np

from remem.backends.base import EmbeddingStore, StoredFact
from remem.types import Candidate


class VectorBackend:
    name = "vector"

    def __init__(self, embedder: Any) -> None:
        self.embedder = embedder
        self.store = EmbeddingStore(embedder)
        self.facts: list[StoredFact] = []
        self._id_to_row: dict[str, int] = {}
        self._dim: int = int(getattr(embedder, "dim", 0))
        self._buf: np.ndarray | None = None
        self._n: int = 0

    def vector_of(self, fact_id: str) -> np.ndarray | None:
        idx = self._id_to_row.get(fact_id)
        if idx is None or self._buf is None:
            return None
        return self._buf[idx]

    def _ensure_capacity(self, needed: int, dim: int) -> None:
        if self._buf is None:
            cap = max(64, needed)
            self._dim = dim
            self._buf = np.empty((cap, dim), dtype=np.float32)
            return
        if needed <= self._buf.shape[0]:
            return
        new_cap = max(needed, self._buf.shape[0] * 2)
        grown = np.empty((new_cap, self._dim), dtype=np.float32)
        grown[: self._n] = self._buf[: self._n]
        self._buf = grown

    def ingest(self, facts: list[StoredFact]) -> None:
        if not facts:
            return
        vecs = [self.store.add(f) for f in facts]
        arr = np.asarray(vecs, dtype=np.float32)
        self._append_rows(facts, arr)

    def ingest_with_vectors(self, facts: list[StoredFact], vecs: np.ndarray) -> None:
        """Fast bulk ingestion when float32 embeddings were already loaded from storage."""
        if not facts:
            return
        arr = np.asarray(vecs, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        self._append_rows(facts, arr)

    def _append_rows(self, facts: list[StoredFact], arr: np.ndarray) -> None:
        count, dim = arr.shape
        start = self._n
        self._ensure_capacity(start + count, dim)
        assert self._buf is not None
        self._buf[start : start + count] = arr
        for offset, fact in enumerate(facts):
            self._id_to_row[fact.fact_id] = start + offset
        self._n = start + count
        self.facts.extend(facts)

    def candidates(self, query: str, *, k: int) -> tuple[list[Candidate], float]:
        t0 = time.perf_counter()
        n = self._n
        if not n or k <= 0 or self._buf is None:
            return [], 0.0
        q = np.asarray(self.embedder.embed_one(query), dtype=np.float32)
        sims = self._buf[:n] @ q
        facts = self.facts
        if k >= n:
            order = sorted(range(n), key=lambda i: (-float(sims[i]), facts[i].fact_id))
        else:
            # O(N) exact top-k with deterministic fact_id tie-breaking at the k-th boundary
            kth_idx = n - k
            part = np.argpartition(sims, kth_idx)[kth_idx:]
            kth_val = float(sims[part].min())
            strict = np.flatnonzero(sims > kth_val).tolist()
            if len(strict) < k:
                need = k - len(strict)
                ties = np.flatnonzero(sims == kth_val).tolist()
                if len(ties) > need:
                    ties = heapq.nsmallest(need, ties, key=lambda i: facts[i].fact_id)
                picked = strict + ties
            else:
                picked = strict
            order = sorted(picked, key=lambda i: (-float(sims[i]), facts[i].fact_id))[:k]
        out = [
            Candidate(
                fact_id=facts[i].fact_id,
                text=facts[i].text,
                tokens=facts[i].tokens,
                time=facts[i].time,
                sim=float(sims[i]),
                base_rank=r,
                confidence=facts[i].confidence,
                entities=facts[i].entities,
                attribute_keys=facts[i].attribute_keys,
                source=self.name,
            )
            for r, i in enumerate(order)
        ]
        return out, (time.perf_counter() - t0) * 1000.0
