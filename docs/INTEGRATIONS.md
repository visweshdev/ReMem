# Integrations and tools

ReMem's core install requires only `numpy` and `pyyaml`. Optional extras add local neural embeddings, vector stores, LLM fact extraction, LangChain retrieval, MCP server integration, token counting, and inspection tools.

## Real embeddings and vector stores

Install `sentence-transformers`, FAISS, or Chroma via optional extras:

```python
from remem import ReMem
from remem.embedders import SentenceTransformerEmbedder      # pip install -e ".[embeddings]"
from remem.backends import FaissBackend, ChromaBackend        # pip install -e ".[faiss]" / ".[chroma]"

emb = SentenceTransformerEmbedder("all-MiniLM-L6-v2")        # free, runs locally
mem = ReMem("~/.remem/app", embedder=emb, backend=FaissBackend(emb))
```

The built-in hash embedder (`remem.offline.ConceptHashEmbedder`) exists for tests and offline demos; use a real model in practice. `remem.llm.OpenAIEmbedder` wraps any OpenAI-compatible embeddings endpoint. Persistent `ChromaBackend(emb, path=..., collection=...)` stores hydrate stored facts automatically on reopen and upsert idempotently on ingest. Any object with `ingest(facts)` and `candidates(query, k)` works as a backend.

## Facts from raw conversations (LLM extraction)

```python
from openai import OpenAI
from remem import ReMem
from remem.extract import LLMFactExtractor, LLMUpdateChecker

client = OpenAI()
mem = ReMem("my_memory", update_checker=LLMUpdateChecker(client, model="gpt-4o-mini"))
mem.add_conversation(transcript, extractor=LLMFactExtractor(client, model="gpt-4o-mini"))
```

Without an extractor, `add_conversation` stores each sentence as a note. With an extractor, the update checker decides whether a newer state fact replaces an older fact with the same entity and attribute. Without a checker, both stay active. Use `update="keep"` with `add` when recording an additional value. Search hits from extracted facts include the source transcript.

## LangChain retriever

```python
from remem.integrations.langchain import ReMemRetriever      # pip install -e ".[langchain]"
retriever = ReMemRetriever(memory=mem, k=5, task="support")
docs = retriever.invoke("Which plan is the customer on?")
retriever.feedback(success=True, used_ids=[docs[0].metadata["id"]])
```

Runnable example: [`examples/langchain_retriever.py`](../examples/langchain_retriever.py).

## MCP server details

Claude Code:

```bash
pip install -e ".[mcp,embeddings]"
claude mcp add remem --env REMEM_EMBEDDER=sentence-transformers -- remem-mcp
```

Claude Desktop (`claude_desktop_config.json`):

```json
{"mcpServers": {"remem": {"command": "remem-mcp", "env": {"REMEM_PATH": "C:/Users/you/.remem/work", "REMEM_EMBEDDER": "sentence-transformers"}}}}
```

The server exposes `remember`, `recall`, `feedback`, `inspect`, `list_memories`, and `stats`. If `remember` declares a replacement with `is_update=true` for a served state memory, the server blames the corrected memory on unreported recalls. A later `recall` for the same `task` marks earlier unreported recalls as weak successes, crediting the previously recalled memories weakly (presence-only credit). Inferred outcomes are noisier than explicit ones and have not been benchmarked separately.

Environment variables:
- `REMEM_PATH`: store directory (default `~/.remem/default`)
- `REMEM_EMBEDDER`: `hash` (default) or `sentence-transformers`
- `REMEM_ST_MODEL`: sentence-transformers model name
- `REMEM_AUTO_FEEDBACK`: set to `0` to turn inferred feedback off

See also: [Claude Desktop setup guide](../examples/claude_desktop_mcp.md).

## Dashboard, inspector, and token counting

```bash
python -m remem.viz.dashboard ~/.remem/myproject -o memory.html          # self-contained HTML; open in a browser
python -m remem.viz.ledger_cli ~/.remem/myproject --list --state LOW_VALUE
remem migrate ~/.remem/legacy_json_store                                 # upgrade JSON store to SQLite WAL (keeps backup)
```

Token budgets use a word-and-punctuation proxy by default. Install `.[tokenizer]`, then use `remem.offline.set_tokenizer("tiktoken")` or set `REMEM_TOKENIZER=tiktoken` before storing memories to count tokens with `cl100k_base`.

## Reproducing the experiments

All core tests and local workflow benchmarks run free and locally:

```bash
python -m pip install -e ".[dev]"
python -m pytest tests -q
python examples/workflow_assistant.py --split test
```

Use the evaluation reports for model setup, dataset versions, and exact run commands:
- [Reproduction guide](REPRODUCING.md)
- [LongMemEval and MemoryAgentBench](SUPERSESSION_EVALUATION.md)
- [LoCoMo feedback ablation](FEEDBACK_ABLATION.md)
- [Support-routing workflow](WORKFLOW_ASSISTANT.md)
