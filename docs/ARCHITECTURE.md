# Technical architecture

This document covers ReMem's internal architecture, utility model, outcome attribution, retention state machine, contradiction handling, cost-aware selection, SQLite WAL persistence, and engineering tradeoffs. For a compact design summary and historical deviations, see [DESIGN.md](DESIGN.md).

## Contents

1. [Problem](#1-problem)
2. [Architecture](#2-architecture)
3. [Memory utility model](#3-memory-utility-model)
4. [Outcome feedback and credit assignment](#4-outcome-feedback-and-credit-assignment)
5. [Adaptive retention](#5-adaptive-retention)
6. [Contradiction and staleness](#6-contradiction-and-staleness)
7. [Cost-aware retrieval](#7-cost-aware-retrieval)
8. [Additional mechanisms](#8-additional-mechanisms)
9. [Storage, concurrency, and engineering tradeoffs](#9-storage-concurrency-and-engineering-tradeoffs)

## 1. Problem

Long-horizon agents accumulate thousands of memories. Which to show, keep, shrink or retire depends on whether they *help the agent succeed*, which similarity cannot tell you: a memory can be close to every query and never useful; another can be rarely needed and indispensable; a third can be correct once and false after a migration.

## 2. Architecture

```mermaid
flowchart LR
  Q[query, task class, as-of] --> B[Backend: flat vector]
  B -->|over-fetched pool| V[validity + retention filter]
  L[(Memory ledger, keyed by fact id)] --> F[feature builder]
  V --> F --> U[utility model]
  U --> S[selector + similarity guard]
  S --> C[context] --> A[agent]
  A --> T[trace: answer, citations, tool args] --> AT[credit assignment]
  A --> O[outcome] --> AT
  AT --> L
  L --> R[retention state machine]
  I[ingest] --> CD[contradiction detector + schema learner] --> L
  O -. failed action used a stale memory .-> CD
```

| Module (`remem/`) | Role |
|---|---|
| `ledger.py`, `types.py` | per-memory state, statistics, validity, lifecycle events, and JSON export/import |
| `storage.py` | SQLite WAL persistence (`remem.db`), durable `pending_searches`, and legacy JSON migration |
| `features.py`, `utility.py` | feature groups; transparent heuristic and L2 logistic regression |
| `attribution.py` | credit assignment: presence / signals / signals + leave-one-out (all or ambiguous-only) |
| `contradiction.py` | supersession, validity intervals, volatile-attribute confidence decay, outcome-triggered invalidation, schema learning |
| `retention.py` | the state machine and revival |
| `selection.py`, `system.py` | rank packing vs knapsack; `ReMemSystem.ingest / retrieve / observe`; guard and exploration |
| `backends/` | `Backend` protocol and the flat-vector backend |
| `offline.py` | deterministic hash embedder (tests and offline demos) |
| `llm.py` | OpenAI-compatible embeddings |
| `viz/ledger_cli.py` | developer inspector |
| `api.py` | `ReMem`: the high-level, persistent API (`add`, `search`, `feedback`, `inspect`, `add_conversation`) |
| `mcp_server.py` | MCP server (`remem-mcp`) exposing remember / recall / feedback / inspect |
| `embedders.py`, `backends/stores.py` | sentence-transformers embeddings; FAISS and Chroma backends |
| `extract.py`, `integrations/langchain.py` | LLM fact extraction; LangChain retriever |
| `viz/dashboard.py` | self-contained HTML dashboard |

## 3. Memory utility model

Target: `P(memory contributes to a successful outcome | features at retrieval time)`. Four feature groups let ablations switch information sources off: **static** (similarity, gap to best, backend rank, recency, confidence, token cost), **history** (retrieval count/recency, frequency-based baseline), **outcome** (Beta-posterior contribution rate overall and per task class, waste rate, blame rate, posterior std), **contradiction** (stale flag, contradiction count).

* `HeuristicUtility`: documented weighted sum (weights are design choices, listed in `remem/utility.py`).
* `LearnedUtility`: L2 logistic regression (numpy Newton/IRLS, deterministic) that you can fit on your own feedback traces; labels are *observed* (attributed credit ≥ 0.5 on a successful task). No trained model ships with the library; the default is the heuristic.
* Exploration: `+ c·posterior_std` (UCB-style) by default; Thompson sampling is available ([§8](#8-additional-mechanisms)).

## 4. Outcome feedback and credit assignment

`retrieve → agent acts → success/failure → credit assignment → ledger update → retention`. Only **shown** memories receive feedback (bandit feedback), so retention reacts to evidence of uselessness *when shown*, never to low retrieval frequency.

Credit uses observable signals only: whether the agent **cited** the memory (self-reported, noisy) and whether the memory **contains a value the agent committed to**. Credit is per memory (not split equally); failures assign *blame* to memories that were cited (`used_ids`) or whose value was used. Optional **leave-one-out replay** upgrades memories whose removal flips success to failure. Stated limitations: citations are self-reported; value use is lexical (a decoy mentioning the answer counts); LOO needs a replayable agent and under-credits redundant copies; none of it establishes causality.

## 5. Adaptive retention

States `ACTIVE, LOW_VALUE, COMPRESSED, ARCHIVED, INVALIDATED`; every transition is logged with its reason; nothing is deleted (`original_text` is kept). Transitions depend on the posterior contribution rate and the number of *exposures*; demotions apply per task class ("useless for deploys" ≠ "useless for approvals"); credited use revives; memories with accumulated credit cannot be archived. A frequency-prune **control** exists only to show what this design avoids.

## 6. Contradiction and staleness

At ingest, two state-asserting facts conflict when they share an `(entity, attribute)` key and differ in *value-bearing* tokens. Single-valued attributes supersede on key match; otherwise explicit update wording ("migrated", "no longer") is required. The old fact gets `valid_to` and state `INVALIDATED`; it is excluded from default retrieval but returned for historical `as_of` queries. A failed action that relied on memory M (cited or value-used) while a newer differing same-key fact exists supersedes M (outcome-triggered, including default `update="check"` facts, while skipping `update="keep"`). Learned single-valued schema state persists across restarts in SQLite (`remem.db`, `meta` table; or `ledger.json` in unmigrated legacy stores). Confidence decays only for attributes observed to change, so old-but-true facts are not punished for age.

## 7. Cost-aware retrieval

Candidates with predicted `p < p_floor` are not worth context; under a hard token budget an exact 0/1 knapsack maximises Σ(`p - cost_lambda * tokens / 100`) subject to count and token limits, and without a budget `cost_aware` selects the top-k candidates by that token-adjusted value. Tokens are a word+punctuation proxy by default (optional `tiktoken` support). Additivity of expected utility is an approximation (a task needing two memories only succeeds with both).

## 8. Additional mechanisms

None of these has been shown to help on real data; [EVALUATION.md](EVALUATION.md) has the real-data results.

1. **Similarity guard** (`selection.guard_top`, default 3): the top-m most similar candidates are always served unless the ledger has evidence they are useless for this task class (shown ≥ 3 times, class contribution rate < 0.2). Targets a measured failure: the utility layer pushing a correct, highly similar memory out of context.
2. **Thompson sampling** as an alternative exploration rule (`utility.explore_mode: thompson`); the default is a UCB-style bonus.
3. **Learned single-valued-attribute schema** (`contradiction.learn_schema`): an attribute becomes single-valued after ≥ 2 outcome confirmations (failed actions that used a stale value, or explicit replacement wording) with posterior ≥ 0.6; counter-evidence (an older value still credited after a newer one arrived) blocks it. Pending conflicts are superseded retroactively.
4. **Cheaper leave-one-out** (`attribution.loo_policy: ambiguous`): replay only memories where exactly one of cited/used holds.
5. **OpenAI-compatible embeddings** (`remem/llm.py`). The fact extractor's prompt (`remem/extract.py`) is used with a real local model in [EVALUATION.md](EVALUATION.md).

## 9. Storage, concurrency, and engineering tradeoffs

### Persistence and concurrency

`ReMem` (`remem/api.py`) persists to a single SQLite WAL database (`<path>/remem.db`) managed by `SQLiteStore` (`remem/storage.py`) across six tables: `facts` (with cached `float32` embeddings keyed by `embedder_key`), `memory_state` (with monotonic `updated_rev`), `events`, `pending_searches` (capped at 1,000), `meta`, and `schema_version`.

- **Dirty-row commits:** `add()`, `search()`, and `feedback()` write only modified `memory_state` rows and newly appended `events` rather than rewriting the full ledger, keeping `add` latency flat at ~0.3 ms p50 from 1K to 100K memories ([BENCHMARKS.md](BENCHMARKS.md)).
- **Multi-process safety:** Writers serialize via `BEGIN IMMEDIATE` transactions with busy retry, compute slow neural embeddings and update-checker calls outside the write lock, and incrementally pull missed `facts` and `memory_state` rows whenever SQLite's `revision` advances.
- **Durable feedback:** `pending_searches` lives in SQLite, so `feedback(search_id, ...)` works across process restarts and separate CLI invocations.

### Key engineering tradeoffs

| Design choice | What it buys | What it gives up / when it breaks |
|---|---|---|
| **In-memory `float32` vector buffer (`VectorBackend`) + `np.argpartition`** | Exact cosine search, deterministic `fact_id` tie-breaking, zero external DB dependencies, and **5.3 ms p95** search overhead at 10K memories (**10.0 ms** at 100K, excluding embedding inference). | Full corpus vectors live in RAM (~150 MB at 100K × 384-d) and cold startup loads linearly (~3.6 s at 100K). Beyond ~100K memories per store, switch to `FaissBackend` or `ChromaBackend`. |
| **Immutable backend + sidecar ledger filtering** | Any vector store can plug in via a two-method `Backend` protocol; full auditability and `as_of` time travel without mutating index entries. | Relies on over-fetching (`pool_size`, default 30) and post-filtering. If a hot topic accumulates dozens of `INVALIDATED` or `ARCHIVED` versions, active facts can be pushed outside the candidate pool unless `pool_size` is raised. |
| **Conservative supersession (`update="check"` default)** | Prevents broad LLM-extracted keys from silently retiring valid facts (the root cause of ReMem 0.2's −18.1 pp drop on LongMemEval knowledge-update QA). | Lower recall on corpora with implicit updates and no transition cues or update checker (e.g., 29% vs. 80% top-1 on MemoryAgentBench FactConsolidation). Callers with structured schemas should pass `update="replace"`. |
| **Heuristic utility default + similarity guard (`guard_top=3`)** | Works out of the box with no training data, stays interpretable (`Hit.why`), and prevents the ranking layer from hiding a strong semantic match before per-class failure evidence accumulates. | Heuristic weights are hand-tuned, not optimal for every domain; `LearnedUtility` requires collecting your own traces, and cold-start memories always begin at the prior (no cross-memory embedding adaptation like RMM). |
| **Observable credit signals + optional LOO replay** | Learns without ground truth using citations, lexical value overlap, and task success/failure; requires no changes to the underlying LLM. | Citations are self-reported and noisy, lexical overlap can credit decoys that happen to contain the answer token, and `signals_loo` requires a deterministic, side-effect-free replay callback at the cost of extra agent calls. |
| **Additive 0/1 knapsack selection** | Exact token-budget packing up to 1,500 tokens (density-greedy above that) with low overhead. | Assumes per-memory utilities add independently; ignores complementarity (multi-hop queries needing two facts together) and redundancy (near-duplicate facts both scoring high). |
| **Single-file SQLite WAL** | Zero-ops local deployment, crash-safe atomic commits, durable cross-restart `pending_searches`, and O(1) dirty-row writes. | Serialized single-writer lock on local disk — suited to single-host agents, CLIs, and local MCP servers, not horizontally distributed multi-node services. |
