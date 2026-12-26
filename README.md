<p align="center">
  <img src="docs/img/banner.svg" alt="ReMem: memory for AI agents that learns what actually helps" width="100%">
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-2f7d5b">
  <a href="https://github.com/visweshdev/ReMem/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/visweshdev/ReMem/actions/workflows/tests.yml/badge.svg"></a>
  <img alt="MCP server" src="https://img.shields.io/badge/MCP-server-6b4fbb">
  <img alt="LangChain retriever" src="https://img.shields.io/badge/LangChain-retriever-1c3c3c">
  <img alt="Runs locally" src="https://img.shields.io/badge/runs-100%25%20local-555">
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#use-it-with-claude-mcp">MCP</a> ·
  <a href="#integrations--tools">Integrations</a> ·
  <a href="#evaluation--limitations">Evaluation &amp; Limitations</a> ·
  <a href="#documentation">Docs</a>
</p>

Most agent memories retrieve whatever *sounds* most similar to the question. That breaks in two everyday ways: a look-alike
note that never helps keeps winning, and a fact that was replaced last week is served right next to its replacement.

**ReMem is a memory layer that learns from outcomes.** After each task you tell it whether the task worked and which
memories helped. It uses that to rank what helps higher, retire what was replaced, demote what never helps, and spend fewer
tokens. Nothing is ever deleted, and every decision can be inspected.

<p align="center">
  <img src="docs/img/demo.gif" alt="Terminal demo: an outdated fact is retired and a useless look-alike note is demoted after feedback" width="100%">
</p>
<p align="center"><sub>Real output of <a href="examples/basic_api.py"><code>examples/basic_api.py</code></a>: the outdated fact is retired, and the note that never helps is demoted to <code>LOW_VALUE</code>.</sub></p>

## Quickstart

Install directly from GitHub (ReMem is not yet published on PyPI):

```bash
pip install "git+https://github.com/visweshdev/ReMem.git"
# Recommended for real semantic search (adds local sentence-transformers embeddings):
pip install "remem[embeddings] @ git+https://github.com/visweshdev/ReMem.git"
```

Or from a local clone:

```bash
git clone https://github.com/visweshdev/ReMem.git
cd ReMem
pip install -e ".[embeddings]"   # core needs only numpy and pyyaml; embeddings adds sentence-transformers
python examples/basic_api.py     # offline demo above
```

```python
from remem import ReMem
from remem.embedders import SentenceTransformerEmbedder

mem = ReMem("my_memory", embedder=SentenceTransformerEmbedder())  # SQLite WAL store; safe across restarts & processes
mem.add("Our server is in east-1.", entity="server", attribute="region")
mem.add("Our server moved to west-2.", entity="server", attribute="region", update="replace")

hits = mem.search("Where is our server?")
print(hits.items[0].text)                                         # Our server moved to west-2.

# ... your agent answers using hits.items ...
mem.feedback(hits.search_id, success=True, used_ids=[hits.items[0].id])      # works even after a restart
```

> [!NOTE]
> Calling `ReMem("my_memory")` without an `embedder` falls back to the offline `ConceptHashEmbedder` and emits a
> `UserWarning` — fine for unit tests and offline demos, weak for real natural-language queries. Use
> `SentenceTransformerEmbedder()` (or `OpenAIEmbedder`) in practice.

Three calls: **add** facts, **search** before answering, **feedback** after. `mem.inspect(id)` shows any memory's state, credit
and history, and `mem.search(..., as_of=timestamp)` asks about the past, when retired facts come back.
State is stored in SQLite (WAL mode) at `<path>/remem.db`, so searches write only the rows they changed, concurrent processes
do not overwrite each other, and `pending_searches` survive restarts. Upgrading an older JSON store (`facts.jsonl` +
`ledger.json`) takes one command and keeps a backup: `remem migrate <path>`.
By default, two facts sharing an entity and attribute stay active unless an update checker confirms a replacement.
Use `update="replace"` when you already know the newer fact replaces the older one.

▶ **New to this? Watch the install video (under 1½ minutes):** [`docs/video/install_and_run.mp4`](docs/video/install_and_run.mp4)
(clone, install, run the demo, try the `remem` shell, use it in your own code, run the tests; every output in it is from a real run).

### No code? Use the `remem` command

```bash
export REMEM_EMBEDDER=sentence-transformers   # optional; defaults to basic hash embedder with a warning
remem add "Our server is in east-1." --entity server --attribute region
remem add "Our server moved to west-2." --entity server --attribute region --replace
remem search "Where is our server?"         # prints search_id for later feedback
remem feedback <search_id> --good --used <fact_id>
remem list                                  # every memory and its state
remem migrate ~/.remem/old_json_store       # upgrade legacy JSON store to SQLite (keeps backup)
remem shell                                 # interactive: search, then type 'good 1' or 'bad [1]'
remem dashboard -o memory.html              # open in a browser
```

Memories are kept in `~/.remem/cli` (change with `--store PATH` or `REMEM_PATH`). `remem --help` lists everything.

## How it works

<p align="center">
  <img src="docs/img/how_it_works.svg" alt="The loop: add facts, search, your agent acts, report the outcome, the memory ledger learns, and the next search is better informed" width="100%">
</p>

Every memory moves through an explicit lifecycle. Each transition is logged with its reason, and nothing is deleted:

```mermaid
stateDiagram-v2
    direction LR
    [*] --> ACTIVE: add
    ACTIVE --> LOW_VALUE: shown often, never helps
    LOW_VALUE --> ACTIVE: helps again
    LOW_VALUE --> COMPRESSED
    COMPRESSED --> ARCHIVED
    ARCHIVED --> ACTIVE: revived by credited use
    ACTIVE --> INVALIDATED: newer fact replaces it
    INVALIDATED --> [*]: still returned for as_of queries
```

| | Plain similarity memory | ReMem |
|---|---|---|
| **Ranking** | similarity only | similarity × usefulness learned from outcomes (transparent heuristic or logistic regression) |
| **Replaced facts** | served next to the new one | retired with a validity interval; still queryable "as of" a past date |
| **Useless look-alikes** | keep winning forever | demoted per kind of task once evidence says they never help |
| **Rarely needed but critical** | pruned if retention is frequency-based | protected: retention reacts to *uselessness when shown*, never to rarity |
| **Context size** | fixed top-k | expected-utility knapsack under a token budget |
| **Explainability** | a score | per-memory ledger: shown / credited / blamed counts, state history, reasons |

For the full utility model, credit assignment, contradiction handling, retention rules, knapsack selection, and [storage & engineering tradeoffs](docs/ARCHITECTURE.md#9-storage-concurrency-and-engineering-tradeoffs), see [Technical architecture](docs/ARCHITECTURE.md).

## Use it with Claude (MCP)

ReMem ships an MCP server, so Claude Code, Claude Desktop or any MCP client can use it as long-term memory:

```bash
pip install "remem[mcp,embeddings] @ git+https://github.com/visweshdev/ReMem.git"   # or: pip install -e ".[mcp,embeddings]" from a clone
claude mcp add remem --env REMEM_EMBEDDER=sentence-transformers -- remem-mcp     # Claude Code
```

The model gets `remember`, `recall`, `feedback`, `inspect`, `list_memories` and `stats`. A `remember` call with `is_update=true`
declares a replacement for older facts with the same entity and attribute. With automatic feedback enabled, a correction counts
as a failure, and moving on without one counts as a weak success. See [Claude Desktop setup](examples/claude_desktop_mcp.md) and
[MCP server details](docs/INTEGRATIONS.md#mcp-server-details).

## Integrations & tools

Core ReMem needs only `numpy` and `pyyaml`. Optional extras plug into your stack — full snippets and configuration live in [`docs/INTEGRATIONS.md`](docs/INTEGRATIONS.md):

- **Embeddings & vector stores** — local `sentence-transformers`, `OpenAIEmbedder`, `FaissBackend`, and persistent `ChromaBackend` ([guide](docs/INTEGRATIONS.md#real-embeddings-and-vector-stores))
- **Conversation extraction** — `LLMFactExtractor` + `LLMUpdateChecker` via `mem.add_conversation(...)` ([guide](docs/INTEGRATIONS.md#facts-from-raw-conversations-llm-extraction))
- **LangChain retriever** — drop-in `ReMemRetriever` with outcome feedback ([guide](docs/INTEGRATIONS.md#langchain-retriever) · [`examples/langchain_retriever.py`](examples/langchain_retriever.py))
- **Inspection & token budgets** — self-contained HTML dashboard (`remem.viz.dashboard`), ledger CLI inspector, and optional `tiktoken` counting ([guide](docs/INTEGRATIONS.md#dashboard-inspector-and-token-counting))

## Evaluation & Limitations

> [!IMPORTANT]
> **Research prototype.** On LongMemEval's knowledge-update questions, ReMem 0.2 answered **45.8%** correctly vs
> **63.9%** for plain search over raw chat. Rule-based fact replacement on LLM-extracted keys retired correct facts.
> In a 72-question rerun, source-checked ReMem scored **69.4%**, raw cosine **62.5%**, and newest-per-key **45.8%**.
> The paired difference against raw cosine remains uncertain. [Regression results](docs/SUPERSESSION_EVALUATION.md#longmemeval-results)

Real benchmark, real LLM, nothing simulated: LongMemEval's 72 knowledge-update questions (qwen2.5:3b extracting and answering, qwen3-coder:30b judging with LongMemEval's rule):

<p align="center">
  <img src="docs/img/evidence.png" alt="LongMemEval knowledge-update answer accuracy minus plain search: extracted facts -1.4 pp (95% CI -13.9 to +11.1); newest fact per key -18.1 pp (95% CI -31.9 to -4.2); ReMem -18.1 pp (95% CI -31.9 to -4.2)" width="90%">
</p>

| System (same 15 candidate turns per question, 5 served) | Answer accuracy | Newest fact in context | Only the outdated fact in context |
|---|---:|---:|---:|
| Plain search over raw chat turns | **63.9%** | 75.0% | 19.4% |
| LLM-extracted facts, similarity only | 62.5% | 80.6% | 13.9% |
| Extracted facts + keep newest fact per key (rule) | 45.8% | 55.6% | 13.9% |
| Extracted facts + **ReMem 0.2** | 45.8% | 58.3% | 12.5% |

- **470-question LongMemEval retrieval study (`all-MiniLM-L6-v2`):** ReMem scored **72.55%** `turn_recall@5` vs **70.64%** for plain cosine search (**+1.91 pp**, 95% CI **+0.43 to +3.40**, McNemar $p = 0.0225$) and **34.68%** for recency-first `newest_fact` (**+37.87 pp**); `newest_evidence@5` improved **+2.55 pp** (12–0 wins, $p = 0.0005$). Because single-shot raw-turn gains are modest (~2 pp) and the 470-question LLM QA + Mem0 run is still pending, claims remain narrowed to these verified regimes. [Protocol](docs/MAIN_CLAIM_PROTOCOL.md) · [Results](docs/MAIN_CLAIM_RESULTS.md)
- **LongMemEval source-checked rerun (72 questions):** source-checked ReMem scored **69.4%** vs **62.5%** for raw cosine (+6.9 pp, 95% CI −5.6 to +18.1) and **45.8%** for newest-per-key (+23.6 pp, 95% CI +11.1 to +36.1). [Supersession evaluation](docs/SUPERSESSION_EVALUATION.md)
- **LoCoMo feedback ablation (80 held-out questions):** compares plain search with ReMem feedback off/on under shared token budgets. [Protocol and results](docs/FEEDBACK_ABLATION.md)
- **Controlled support-routing workflow (20 unseen seeds):** feedback improved held-out routing from **73.85%** to **95.63%** under explicit task outcomes with a deterministic reader. [Workflow, costs, and limits](docs/WORKFLOW_ASSISTANT.md)

### Key limitations

- **Comparison with plain search remains uncertain:** the v0.2 LongMemEval run favored plain search by 18.1 pp, and the source-checked rerun's +6.9 pp gain over raw cosine has a paired 95% CI spanning zero.
- **Supersession on LLM-extracted keys is risky:** naive key matching retired correct facts; the current API requires an explicit `update="replace"` or a confirmed `LLMUpdateChecker` verdict.
- **Feedback evidence is from controlled tasks:** LoCoMo uses reference-graded generated chats and support-routing uses a simulated dispatcher; real deployment outcomes and MCP inferred feedback remain unbenchmarked.
- **Credit signals have limits:** citations are self-reported, value overlap is lexical, and leave-one-out requires a side-effect-free replay callback.

See [`docs/EVALUATION.md`](docs/EVALUATION.md) for the complete methodology, retrieval tables, failure analysis, and future work, and [`docs/RELATED_WORK.md`](docs/RELATED_WORK.md) for how ReMem compares with RMM, Zep/Graphiti, and Mem0.

## Documentation

| Guide | What it covers |
|---|---|
| [Technical architecture](docs/ARCHITECTURE.md) | Utility model, credit assignment, adaptive retention, contradiction/staleness, knapsack, SQLite storage & tradeoffs |
| [Storage & speed benchmarks](docs/BENCHMARKS.md) | SQLite WAL add/search/startup latency and disk footprint at 1K, 10K, and 100K memories |
| [Integrations & tools](docs/INTEGRATIONS.md) | Embeddings, FAISS/Chroma, LLM extraction, LangChain retriever, MCP config, dashboard, CLI inspector, reproduction |
| [Evaluation & failure analysis](docs/EVALUATION.md) | Full LongMemEval & LoCoMo methodology, tables, limitations, failure analysis, and future work |
| [Main-claim protocol & 470-Q results](docs/MAIN_CLAIM_RESULTS.md) | Documented 470-question LongMemEval evaluation protocol, paired CIs, McNemar tests, and Mem0 QA harness |
| [Supersession evaluation](docs/SUPERSESSION_EVALUATION.md) | 72-question source-checked rerun, MemoryAgentBench transfer check, temporal/multi-session retrieval, traces |
| [Feedback ablation](docs/FEEDBACK_ABLATION.md) | LoCoMo outcome-feedback protocol, paired intervals, and representative cases |
| [Support-routing workflow](docs/WORKFLOW_ASSISTANT.md) | Multi-session workflow benchmark, leave-one-out replay, latency, and token budgets |
| [Design note](docs/DESIGN.md) | Compact system overview and deviations discovered while building |
| [Related work](docs/RELATED_WORK.md) | Verified comparison with Mem0, Zep/Graphiti, and RMM |
| [Reproducing results](docs/REPRODUCING.md) | Clean-install wheel checks and independent benchmark reproduction |

## Repository map

```
remem/                 library: api.py (ReMem), cli.py (`remem`), mcp_server.py, system.py, ledger, utility,
                       attribution, contradiction, retention, selection, backends/, embedders.py, extract.py,
                       integrations/, viz/
experiments/           LongMemEval, LoCoMo, MemoryAgentBench, and the alternate-model pilot
examples/              Python and LangChain examples, support-routing workflow, and MCP setup
tests/                 unit tests
results/               published configurations, scores, and per-question traces
docs/                  architecture, integrations, evaluation reports, reproduction guide, and demo media
dev/                   development simulator, tests, and archived results
.github/               CI, optional integration checks, release workflow, and templates
CHANGELOG.md, CONTRIBUTING.md, SECURITY.md, CITATION.cff
```

License: MIT (see `LICENSE`). © 2026 Viswesh Kesarla.

## Acknowledgement

Motivated by gaps observed in the MemForest agent-memory system (Chen et al.): https://github.com/Concyclics/MemForest
