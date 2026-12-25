# Storage & Retrieval Speed Benchmarks

Measured with [`experiments/bench_storage.py`](../experiments/bench_storage.py) using SQLite WAL storage (`remem.db`), `VectorBackend` (contiguous float32 buffer + `np.argpartition` top-k), and 384-dimensional unit vectors (matching `all-MiniLM-L6-v2`).

**Scope:** Measurements capture ReMem's full storage, vector scan, ranking, guard, selection, and SQLite WAL dirty-row commit overhead, **excluding** neural embedding model inference (pre-cached 384-d unit vectors).

## Results (1K, 10K, and 100K memories)

Target: **< 50 ms p95 search overhead at 10K memories** (excluding the embedding model).

| Memories | Add p50 | Add p95 | Search p50 | Search p95 | Search p99 | Cold startup p50 | DB size |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1,000** | 0.32 ms | 0.51 ms | 2.23 ms | **3.50 ms** | 7.15 ms | 45.2 ms | 3.0 MB |
| **10,000** | 0.29 ms | 0.52 ms | 3.56 ms | **5.34 ms** | 8.87 ms | 366.2 ms | 24.0 MB |
| **100,000** | 0.34 ms | 0.56 ms | 7.57 ms | **10.01 ms** | 190.19 ms | 3,607.5 ms | 232.4 MB |

Raw JSON output: [`results/storage_benchmark.json`](../results/storage_benchmark.json).

### Environment

- Python 3.14.3, SQLite 3.50.4 (WAL mode, `synchronous=NORMAL`, `cache_size=-32000`, `wal_autocheckpoint=4000`)
- Windows 11, 18 logical CPUs
- `dim = 384`, `k = 5`, `pool_size = 30`, 50 steady-state `add()` calls, 100 `search()` calls after 5 warmup queries, 3 cold reopens per scale

### Notes

- **O(1) write overhead:** Because `add()` and `search()` write only dirty `memory_state` rows, newly appended `events`, and one `pending_searches` row (instead of rewriting all of `ledger.json`), `add` latency stays flat at ~0.3 ms p50 from 1K to 100K memories.
- **Sub-10 ms p95 search at 10K (and ~10 ms at 100K):** Pre-allocated float32 buffers avoid per-add matrix rebuilds, and `np.argpartition` replaces full-corpus Python sorting while preserving deterministic `fact_id` tie-breaking. Occasional p99 spikes at 100K reflect periodic WAL checkpoints.
- **Fast cold startup:** Fact embeddings are stored alongside `facts` as float32 blobs keyed by `embedder_key`, so reopening a 100K store avoids re-embedding all 100K texts.

## Reproduce

```bash
python experiments/bench_storage.py --out results/storage_benchmark.json
```
