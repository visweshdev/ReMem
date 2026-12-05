"""Vector-store backends: FAISS (exact inner product) and Chroma (HNSW, cosine).

Both implement the `Backend` protocol (`ingest(facts)`, `candidates(query, k)`), so they drop into
`ReMem(..., backend=...)`, `ReMemSystem` pools and the benchmark. Similarity in the returned candidates is always
recomputed with the shared embedder, so every backend reports comparable `sim` values.

    pip install faiss-cpu      # FaissBackend
    pip install chromadb       # ChromaBackend
"""

from __future__ import annotations

import json
import time
import uuid

import numpy as np

from remem.backends.base import EmbeddingStore, StoredFact
from remem.types import Candidate


def _candidate(f: StoredFact, sim: float, rank: int, source: str) -> Candidate:
    return Candidate(fact_id=f.fact_id, text=f.text, tokens=f.tokens, time=f.time, sim=float(sim), base_rank=rank,
                     confidence=f.confidence, entities=f.entities, attribute_keys=f.attribute_keys, source=source)


class FaissBackend:
    name = "faiss"

    def __init__(self, embedder) -> None:
        try:
            import faiss
        except ImportError as exc:  # pragma: no cover
            raise ImportError("pip install faiss-cpu") from exc
        self._faiss = faiss
        self.embedder = embedder
        self.store = EmbeddingStore(embedder)
        self.index = faiss.IndexFlatIP(embedder.dim)
        self.facts: list[StoredFact] = []

    def ingest(self, facts: list[StoredFact]) -> None:
        if not facts:
            return
        vecs = np.asarray([self.store.add(f) for f in facts], dtype=np.float32)
        self.index.add(vecs)
        self.facts.extend(facts)

    def candidates(self, query: str, *, k: int) -> tuple[list[Candidate], float]:
        t0 = time.perf_counter()
        if not self.facts or k <= 0:
            return [], 0.0
        q = np.asarray([self.embedder.embed_one(query)], dtype=np.float32)
        sims, idx = self.index.search(q, min(k, len(self.facts)))
        out = [_candidate(self.facts[i], s, r, self.name) for r, (s, i) in enumerate(zip(sims[0], idx[0])) if i >= 0]
        return out, (time.perf_counter() - t0) * 1000.0


def _chroma_metadata(f: StoredFact) -> dict[str, str | float]:
    meta: dict[str, str | float] = {
        "time": float(f.time),
        "entities": json.dumps(list(f.entities)),
        "attribute_keys": json.dumps(list(f.attribute_keys)),
        "confidence": float(f.confidence),
        "origin": f.origin,
        "session_id": f.session_id,
        "semantic_role": f.semantic_role,
        "update_policy": f.update_policy,
    }
    if f.source is not None:
        meta["source"] = f.source
    return meta


def _fact_from_chroma(fid: str, doc: str, meta: dict | None) -> StoredFact:
    m = meta or {}
    return StoredFact(
        fact_id=fid,
        text=doc,
        time=float(m.get("time", 0.0)),
        entities=tuple(json.loads(m["entities"])) if "entities" in m else (),
        attribute_keys=tuple(json.loads(m["attribute_keys"])) if "attribute_keys" in m else (),
        confidence=float(m.get("confidence", 1.0)),
        origin=str(m.get("origin", "user")),
        session_id=str(m.get("session_id", "s0")),
        semantic_role=str(m.get("semantic_role", "state")),
        update_policy=str(m.get("update_policy", "auto")),
        source=m.get("source"),
    )


class ChromaBackend:
    """Chroma collection with cosine HNSW. In-memory by default; pass `path` for a persistent Chroma store
    (reopening hydrates stored facts automatically and repeated ingest calls upsert idempotently)."""

    name = "chroma"

    def __init__(self, embedder, *, path: str | None = None, collection: str | None = None) -> None:
        try:
            import chromadb
        except ImportError as exc:  # pragma: no cover
            raise ImportError("pip install chromadb") from exc
        self.embedder = embedder
        self.store = EmbeddingStore(embedder)
        self._client = chromadb.PersistentClient(path=path) if path else chromadb.EphemeralClient()
        self.col = self._client.get_or_create_collection(collection or f"remem_{uuid.uuid4().hex[:8]}",
                                                         metadata={"hnsw:space": "cosine"})
        self.facts: dict[str, StoredFact] = {}
        self._hydrate()

    def _hydrate(self) -> None:
        if self.col.count() == 0:
            return
        res = self.col.get(include=["documents", "metadatas", "embeddings"])
        ids = res.get("ids") or []
        docs = res.get("documents") or []
        metas = res.get("metadatas") or [None] * len(ids)
        embs = res.get("embeddings")
        for i, fid in enumerate(ids):
            doc = docs[i] if i < len(docs) and docs[i] is not None else ""
            meta = metas[i] if i < len(metas) else None
            fact = _fact_from_chroma(fid, doc, meta)
            self.facts[fid] = fact
            if embs is not None and i < len(embs) and embs[i] is not None:
                self.store.vecs[fid] = [float(x) for x in embs[i]]
            else:
                self.store.add(fact)

    def ingest(self, facts: list[StoredFact]) -> None:
        new = [f for f in facts if f.fact_id not in self.facts]
        if not new:
            return
        self.col.upsert(
            ids=[f.fact_id for f in new],
            embeddings=[self.store.add(f) for f in new],
            documents=[f.text for f in new],
            metadatas=[_chroma_metadata(f) for f in new],
        )
        self.facts.update({f.fact_id: f for f in new})

    def candidates(self, query: str, *, k: int) -> tuple[list[Candidate], float]:
        t0 = time.perf_counter()
        if not self.facts or k <= 0:
            return [], 0.0
        q = self.embedder.embed_one(query)
        res = self.col.query(query_embeddings=[q], n_results=min(k, len(self.facts)))
        out = []
        for r, fid in enumerate(res["ids"][0]):
            f = self.facts[fid]
            v = self.store.vecs[fid]
            out.append(_candidate(f, sum(a * b for a, b in zip(q, v)), r, self.name))
        return out, (time.perf_counter() - t0) * 1000.0
