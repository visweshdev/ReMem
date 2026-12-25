"""Reproducible storage & retrieval benchmark at 1K, 10K, and 100K memories.

Measures ReMem's SQLite WAL storage + vector retrieval + ranking + dirty-row write overhead,
excluding the embedding model (using a pre-cached 384-d unit-vector embedder matching MiniLM's dimension).

Usage:
    python experiments/bench_storage.py --out results/storage_benchmark.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sqlite3
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from remem import ReMem  # noqa: E402
from remem.backends.base import StoredFact  # noqa: E402
from remem.storage import DB_FILENAME, SQLiteStore, embedder_key  # noqa: E402
from remem.types import LifecycleEvent, MemoryRecord  # noqa: E402


class PrecomputedBenchEmbedder:
    """384-d deterministic unit-vector embedder with O(1) lookup (measures ReMem overhead excluding model cost)."""

    def __init__(self, dim: int = 384, seed: int = 42) -> None:
        self.dim = dim
        self.model_name = f"bench-precomputed-{dim}"
        self._rng = np.random.default_rng(seed)
        self._vecs: dict[str, list[float]] = {}

    def register(self, text: str, vec: np.ndarray) -> None:
        self._vecs[text] = vec.astype(np.float32).tolist()

    def embed_one(self, text: str) -> list[float]:
        v = self._vecs.get(text)
        if v is None:
            raw = self._rng.standard_normal(self.dim).astype(np.float32)
            raw /= float(np.linalg.norm(raw)) + 1e-12
            v = raw.tolist()
            self._vecs[text] = v
        return v

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_one(t) for t in texts]


def _percentiles(samples_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean_ms": round(float(arr.mean()), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "max_ms": round(float(arr.max()), 3),
    }


def _seed_store(store_dir: Path, n_seed: int, emb: PrecomputedBenchEmbedder, rng: np.random.Generator) -> None:
    """Populate `n_seed` facts directly in a single SQLite transaction so 100K setup takes seconds."""
    # Create via ReMem first so config/meta/schema are initialized identically to production stores
    init_mem = ReMem(store_dir, embedder=emb)
    cfg = init_mem.config
    init_mem.close()

    db_path = store_dir / DB_FILENAME
    store = SQLiteStore(db_path)
    emb_k = embedder_key(emb)
    t_base = 1_700_000_000.0
    try:
        batch_size = 5000
        with store.write_transaction():
            store.set_config(cfg)
            store.set_meta("embedder_key", emb_k)
            for start in range(0, n_seed, batch_size):
                end = min(n_seed, start + batch_size)
                count = end - start
                mat = rng.standard_normal((count, emb.dim)).astype(np.float32)
                norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
                mat /= norms
                recs: list[MemoryRecord] = []
                events: list[tuple[str, LifecycleEvent]] = []
                for offset in range(count):
                    idx = start + offset
                    fid = f"seed_{idx:06d}"
                    text = f"Service svc_{idx % 500} runs deployment unit_{idx} in cluster region_{idx % 12}."
                    fact = StoredFact(
                        fact_id=fid,
                        text=text,
                        time=t_base + idx,
                        entities=(f"svc_{idx % 500}",),
                        attribute_keys=(f"unit_{idx}",),
                        semantic_role="state",
                        update_policy="check",
                    )
                    store.insert_fact(fact, mat[offset], emb_k)
                    toks = fact.tokens
                    rec = MemoryRecord(
                        fact_id=fid,
                        text=text,
                        original_text=text,
                        tokens=toks,
                        original_tokens=toks,
                        created_step=0,
                        time=fact.time,
                        entities=fact.entities,
                        attribute_keys=fact.attribute_keys,
                        semantic_role="state",
                        update_policy="check",
                        valid_from=fact.time,
                    )
                    recs.append(rec)
                    events.append((fid, LifecycleEvent(0, "CREATED", f"t={fact.time:.0f} tokens={toks}")))
                store.upsert_states(recs, updated_rev=1)
                store.append_events(events)
            store.set_meta("revision", "1")
            store.set_meta("ledger_step", "0")
    finally:
        store.close()


def benchmark_scale(
    n_memories: int,
    *,
    n_add: int = 50,
    n_search: int = 100,
    n_startup: int = 3,
    dim: int = 384,
) -> dict[str, Any]:
    rng = np.random.default_rng(1000 + n_memories)
    emb = PrecomputedBenchEmbedder(dim=dim, seed=2000 + n_memories)

    # Pre-register add texts and query vectors so embedding cost is 0 (measuring ReMem overhead only)
    add_texts = [f"Live update fact {i}: service live_{i} deployed version v{i}." for i in range(n_add)]
    query_texts = [f"Which deployment unit runs in service svc_{i % 500}?" for i in range(n_search)]
    for t in add_texts + query_texts:
        v = rng.standard_normal(dim).astype(np.float32)
        v /= float(np.linalg.norm(v)) + 1e-12
        emb.register(t, v)

    with tempfile.TemporaryDirectory(prefix=f"remem_bench_{n_memories}_") as tmp:
        store_dir = Path(tmp) / "store"
        seed_count = max(0, n_memories - n_add)
        _seed_store(store_dir, seed_count, emb, rng)

        # 1. Measure steady-state single add() calls bringing total to n_memories
        mem = ReMem(store_dir, embedder=emb)
        add_ms: list[float] = []
        t_now = 1_701_000_000.0
        for i, text in enumerate(add_texts):
            t0 = time.perf_counter()
            mem.add(text, entity=f"live_{i}", attribute="version", when=t_now + i)
            add_ms.append((time.perf_counter() - t0) * 1000.0)
        assert mem.stats()["memories"] == n_memories

        # 2. Warmup 5 searches, then measure n_search search() calls (overhead excluding embedding model)
        for q in query_texts[:5]:
            mem.search(q, k=5, task="bench", now=t_now + 10_000.0)
        search_ms: list[float] = []
        for q in query_texts:
            t0 = time.perf_counter()
            mem.search(q, k=5, task="bench", now=t_now + 10_000.0)
            search_ms.append((time.perf_counter() - t0) * 1000.0)
        mem.close()
        del mem
        gc.collect()

        # 3. Measure cold startup (reopening existing SQLite store from disk)
        startup_ms: list[float] = []
        for _ in range(n_startup):
            t0 = time.perf_counter()
            reopened = ReMem(store_dir, embedder=emb)
            startup_ms.append((time.perf_counter() - t0) * 1000.0)
            assert reopened.stats()["memories"] == n_memories
            reopened.close()
            del reopened
            gc.collect()

        db_bytes = sum(
            p.stat().st_size
            for p in store_dir.glob("remem.db*")
            if p.is_file()
        )
        return {
            "memories": n_memories,
            "dim": dim,
            "db_size_mb": round(db_bytes / (1024 * 1024), 2),
            "add": _percentiles(add_ms),
            "search": _percentiles(search_ms),
            "startup": _percentiles(startup_ms),
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", default="1000,10000,100000")
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--n-add", type=int, default=50)
    ap.add_argument("--n-search", type=int, default=100)
    ap.add_argument("--n-startup", type=int, default=3)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "storage_benchmark.json")
    a = ap.parse_args()

    scales = [int(x.strip()) for x in a.scales.split(",") if x.strip()]
    results = []
    for n in scales:
        print(f"Benchmarking {n:,} memories (dim={a.dim})...", flush=True)
        row = benchmark_scale(n, n_add=a.n_add, n_search=a.n_search, n_startup=a.n_startup, dim=a.dim)
        results.append(row)
        print(
            f"  N={n:>7,}: add p50={row['add']['p50_ms']:6.2f}ms p95={row['add']['p95_ms']:6.2f}ms | "
            f"search p50={row['search']['p50_ms']:6.2f}ms p95={row['search']['p95_ms']:6.2f}ms | "
            f"startup p50={row['startup']['p50_ms']:7.1f}ms | db={row['db_size_mb']:.1f} MB",
            flush=True,
        )

    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "dim": a.dim,
        "notes": "Search/add exclude embedding model inference (pre-cached 384-d unit vectors); includes SQLite WAL commits.",
        "scales": results,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {a.out}")


if __name__ == "__main__":
    main()
