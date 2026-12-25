"""High-level API: a persistent, outcome-aware memory in a few lines.

    from remem import ReMem
    from remem.embedders import SentenceTransformerEmbedder

    mem = ReMem("~/.remem/project", embedder=SentenceTransformerEmbedder())
    mem.add("The billing service exposes API version v2.", entity="billing", attribute="api_version")
    hits = mem.search("Which API version does billing expose?")
    for h in hits.items:
        print(h.id, h.text, h.score)
    mem.feedback(hits.search_id, success=True, used_ids=[hits.items[0].id])

State on disk (SQLite in WAL mode):
    <path>/remem.db        tables: facts, memory_state, events, pending_searches, meta, schema_version

Searches awaiting feedback are stored in `pending_searches`, so `feedback()` works across restarts and
multiple processes writing to the same store. Legacy JSON stores (`facts.jsonl` + `ledger.json`) remain
readable and can be upgraded with `remem migrate <path>`.

Fact replacement (`add(update=...)`) was evaluated on LongMemEval. Learning from feedback (`feedback`)
is experimental and was evaluated on LoCoMo's generated conversations (see README).
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
import warnings
import weakref
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from remem.backends import StoredFact, VectorBackend
from remem.config import (
    ContradictionConfig,
    RetentionConfig,
    SelectionConfig,
    SystemConfig,
    UtilityConfig,
    from_dict,
    to_dict,
)
from remem.ledger import MAX_EVENTS, MemoryLedger
from remem.offline import ConceptHashEmbedder
from remem.storage import DB_FILENAME, SQLiteStore, embedder_key, is_legacy_json_store
from remem.system import IngestedFact, ReMemSystem
from remem.types import AgentTrace, Context, MemoryRecord, MemState, Outcome, ScoredCandidate


def default_config(top_k: int = 5, budget_tokens: int | None = None) -> SystemConfig:
    """Sensible library defaults: transparent heuristic utility (no trained model needed), feedback on,
    supersession on, adaptive retention, cost-aware selection with the similarity guard."""
    return SystemConfig(
        name="remem",
        backend="vector",
        ranker="heuristic",
        outcome_feedback=True,
        pool_size=30,
        utility=UtilityConfig(kind="heuristic", explore_c=0.5),
        # Legacy facts using the automatic policy treat state attributes as single-valued.
        contradiction=ContradictionConfig(enabled=True, conf_half_life_days=120.0, exclusive_roles=("state",),
                                          learn_schema=True),
        retention=RetentionConfig(mode="adaptive"),
        selection=SelectionConfig(mode="cost_aware", top_k=top_k, budget_tokens=budget_tokens, p_floor=0.12, guard_top=3,
                                  min_sim=0.1),
    )


@dataclass
class Hit:
    id: str
    text: str
    score: float          # ReMem's estimate that this memory will help (0..1)
    similarity: float     # raw cosine similarity to the query
    state: str
    why: str              # top utility components behind the score
    source: str | None = None   # the original text this fact was extracted from (add_conversation / add(source=...))
    time: float | None = None   # when the fact was recorded

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SearchResult:
    search_id: str
    query: str
    items: list[Hit] = field(default_factory=list)
    tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {"search_id": self.search_id, "query": self.query, "tokens": self.tokens,
                "items": [h.to_dict() for h in self.items]}


_ADDITIVE = re.compile(r"\b(also|another|additionally|as well|too|in addition|one of|among)\b", re.I)


def _warn_if_list_like(text: str, new: StoredFact, existing: Any) -> None:
    """Warn when a declared replacement reads like an additional value ("also uses Redis")."""
    if not _ADDITIVE.search(text):
        return
    if any(f.semantic_role == "state" and f.entities == new.entities and f.attribute_keys == new.attribute_keys
           for f in existing):
        warnings.warn(f"{text!r} looks like an additional value for {new.entities[0]}.{new.attribute_keys[0]}, but "
                      "update='replace' can supersede the existing fact. Use update='keep' for an additional value.",
                      UserWarning, stacklevel=3)


class ReMem:
    """Persistent outcome-aware memory over a built-in vector index backed by SQLite (WAL mode).

    Safe for concurrent threads and multiple processes writing to the same store directory.
    """

    def __init__(self, path: str | Path | None = None, *, embedder: Any = None, backend: Any = None,
                 config: SystemConfig | None = None, autosave: bool = True, update_checker: Any = None,
                 _allow_legacy_json: bool = False) -> None:
        """`update_checker(old_text, new_text) -> bool` confirms that a new fact replaces an older one on the same
        entity+attribute (e.g. remem.extract.LLMUpdateChecker). Facts added with update="check" (the default) only
        retire older facts when it says yes; without a checker they never retire anything. Checkers can implement
        `check_with_sources(old_text, new_text, *, old_source, new_source)` to receive the original turns."""
        self.path = Path(path).expanduser() if path is not None else None
        self.autosave = autosave and self.path is not None
        self._lock = threading.RLock()
        if embedder is None:
            warnings.warn(
                "ReMem is using the basic ConceptHashEmbedder (offline lexical hashing). "
                "For semantic search, install sentence-transformers (`pip install \"remem[embeddings]\"`) "
                "and pass `embedder=SentenceTransformerEmbedder()`.",
                UserWarning,
                stacklevel=2,
            )
            self.embedder: Any = ConceptHashEmbedder(dim=256)
        else:
            self.embedder = embedder
        self._emb_key = embedder_key(self.embedder)

        self._store: SQLiteStore | None = None
        self._legacy_json: bool = False
        self._finalizer: weakref.finalize | None = None
        self._synced_revision: int = -1
        self._synced_fact_seq: int = 0
        self._events_loaded: set[str] = set()

        if self.path is not None:
            self.path.mkdir(parents=True, exist_ok=True)
            if is_legacy_json_store(self.path):
                self._legacy_json = True
                if not _allow_legacy_json:
                    warnings.warn(
                        f"Store at {self.path} uses the legacy JSON format (`facts.jsonl` + `ledger.json`). "
                        f"Run `remem migrate \"{self.path}\"` to upgrade to SQLite WAL storage.",
                        UserWarning,
                        stacklevel=2,
                    )
                if (self.path / "config.json").exists() and config is None:
                    config = from_dict(SystemConfig, json.loads((self.path / "config.json").read_text(encoding="utf-8")))
            else:
                self._store = SQLiteStore(self.path / DB_FILENAME)
                self._finalizer = weakref.finalize(self, self._store.close)
                saved_cfg = self._store.get_config()
                if saved_cfg is not None and config is None:
                    config = saved_cfg

        self.config = config or default_config()
        # any object with ingest(facts) / candidates(query, k): VectorBackend, FaissBackend, ChromaBackend, ...
        self.backend = backend if backend is not None else VectorBackend(self.embedder)
        self.system = ReMemSystem(self.config, self.embedder)
        self.update_checker = update_checker
        if update_checker is not None:
            self.system.detector.confirm = self._confirm_update
        self._facts: dict[str, StoredFact] = {}
        self._pending: dict[str, Context] = {}
        self._task_counter = 0

        if self.path is not None:
            if self._legacy_json:
                self._load_legacy_json()
            else:
                self._load_sqlite()

    def close(self) -> None:
        """Close the underlying SQLite connection (if any)."""
        with self._lock:
            if self._store is not None:
                self._store.close()
                self._store = None
            if self._finalizer is not None:
                self._finalizer.detach()
                self._finalizer = None

    def __enter__(self) -> ReMem:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # ── writing ────────────────────────────────────────────────────────────────
    def add(self, text: str, *, entity: str | None = None, attribute: str | None = None, role: str = "state",
            when: float | None = None, fact_id: str | None = None, update: str = "check",
            source: str | None = None) -> str:
        """Store a fact. `entity`/`attribute` (e.g. "billing", "api_version") let a newer fact retire an older one
        with the same key and a different value. Whether it does is set by `update`:
            "check"   (default) only if the update checker confirms it is an update; without a checker, keep both
            "replace" yes: you know this fact updates the older one (e.g. "the server moved to west-2")
            "keep"    never
        Same key alone is not trusted by default: on real data, LLM-extracted keys are broad, and replacing on key
        match retired correct facts (README, Results). `role` other than "state" never supersedes anything.
        `source`: the original text the fact came from, returned with search hits. Returns the fact id."""
        if update not in ("check", "replace", "keep"):
            raise ValueError(f"update must be 'check', 'replace' or 'keep', not {update!r}")
        text = (text or "").strip()
        if not text:
            raise ValueError("cannot remember an empty text")
        with self._lock:
            fid = fact_id or f"fact_{uuid.uuid4().hex[:12]}"
            norm_entity = entity.strip().lower() if entity is not None else ""
            norm_attribute = attribute.strip().lower() if attribute is not None else ""
            fact = StoredFact(fid, text, float(when if when is not None else time.time()),
                              (norm_entity,) if norm_entity else (),
                              (norm_attribute,) if norm_attribute else (), semantic_role=role,
                              update_policy=update if role == "state" else "keep", source=source)

            if self._store is None:
                if fid in self._facts:
                    raise ValueError(f"fact id {fid!r} already exists")
                if role == "state" and norm_entity and norm_attribute and update == "replace":
                    _warn_if_list_like(text, fact, self._facts.values())
                fact = self._ingest(fact)
                if self.path is not None and self._legacy_json:
                    with open(self.path / "facts.jsonl", "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(asdict(fact)) + "\n")
                self._maybe_save_legacy()
                return fid

            # SQLite path: sync before running external update_checker so it sees peers without holding a write lock
            self._sync_if_stale()
            if fid in self._facts:
                raise ValueError(f"fact id {fid!r} already exists")
            if role == "state" and norm_entity and norm_attribute and update == "replace":
                _warn_if_list_like(text, fact, self._facts.values())

            pre_rev = self._synced_revision
            record = self.system.prepare_record(IngestedFact(fact.fact_id, fact.text, fact.time, fact.entities,
                                                             fact.attribute_keys, fact.confidence, fact.semantic_role,
                                                             fact.update_policy))
            confirmed: tuple[tuple[str, str], ...] = ()
            if self.update_checker is not None:
                confirm = partial(self._confirm_update, pending=fact)
                confirmed = self.system.detector.confirmed_updates(record, confirm=confirm)
            fact = replace(fact, confirmed_updates=confirmed)

            # Compute embedding outside the SQLite write lock so slow neural embedders don't block other writers
            vec = self.embedder.embed_one(fact.text)

            with self._store.write_transaction():
                db_rev = self._store.get_revision()
                if db_rev > self._synced_revision:
                    self._sync_from_db_locked()
                if fid in self._facts:
                    raise ValueError(f"fact id {fid!r} already exists")
                if self.update_checker is not None and self._synced_revision != pre_rev:
                    confirm = partial(self._confirm_update, pending=fact)
                    fact = replace(fact, confirmed_updates=self.system.detector.confirmed_updates(record, confirm=confirm))

                # Ingest into backend + ledger + detector
                if hasattr(self.backend, "ingest_with_vectors"):
                    self.backend.ingest_with_vectors([fact], np.asarray([vec], dtype=np.float32))
                else:
                    self.backend.ingest([fact])
                self.system.ingest_record(record, fact.confirmed_updates)
                self._facts[fact.fact_id] = fact
                self._events_loaded.add(fact.fact_id)

                seq = self._store.insert_fact(fact, vec, self._emb_key)
                self._synced_fact_seq = max(self._synced_fact_seq, seq)
                new_rev = db_rev + 1
                if self.autosave:
                    dirty_ids, new_events = self.system.ledger.drain_dirty()
                    dirty_recs = [self.system.ledger.records[i] for i in dirty_ids if i in self.system.ledger.records]
                    self._store.upsert_states(dirty_recs, updated_rev=new_rev)
                    self._store.append_events(new_events)
                    self._store.set_meta("ledger_step", str(self.system.ledger.step))
                    self._store.set_schema_state(self.system.detector.schema_state())
                self._store.set_meta("revision", str(new_rev))
                self._synced_revision = new_rev
            return fid

    def add_conversation(self, text: str, *, extractor: Any = None, when: float | None = None) -> list[str]:
        """Extract facts from raw conversation text and store them. `extractor` is any object with
        `extract(text) -> list[ExtractedFact]` (e.g. remem.extract.LLMFactExtractor); defaults to the
        dependency-free SentenceSplitter, which stores each sentence as a note."""
        from remem.extract import SentenceSplitter
        ex = extractor or SentenceSplitter()
        if when is None and callable(getattr(type(self.update_checker), "check_with_sources", None)):
            when = time.time()
        return [self.add(f.text, entity=f.entity, attribute=f.attribute, role=f.role, when=when, update="check",
                         source=text)
                for f in ex.extract(text)]

    def _confirm_update(self, old: MemoryRecord, new: MemoryRecord, *, pending: StoredFact | None = None) -> bool:
        check_with_sources = getattr(type(self.update_checker), "check_with_sources", None)
        if check_with_sources is None:
            return bool(self.update_checker(old.original_text, new.original_text))
        if old.time >= new.time:
            return False
        old_fact = pending if pending is not None and pending.fact_id == old.fact_id else self._facts[old.fact_id]
        new_fact = pending if pending is not None and pending.fact_id == new.fact_id else self._facts[new.fact_id]
        return bool(self.update_checker.check_with_sources(old.original_text, new.original_text,
                                                           old_source=old_fact.source, new_source=new_fact.source))

    def _ingest(self, fact: StoredFact, *, replay: bool = False) -> StoredFact:
        record = self.system.prepare_record(IngestedFact(fact.fact_id, fact.text, fact.time, fact.entities,
                                                         fact.attribute_keys, fact.confidence, fact.semantic_role,
                                                         fact.update_policy))
        if not replay:
            confirm = partial(self._confirm_update, pending=fact) if self.update_checker is not None else None
            fact = replace(fact, confirmed_updates=self.system.detector.confirmed_updates(record, confirm=confirm))
        self.backend.ingest([fact])
        self.system.ingest_record(record, fact.confirmed_updates)
        self._facts[fact.fact_id] = fact
        self._events_loaded.add(fact.fact_id)
        return fact

    # ── reading ────────────────────────────────────────────────────────────────
    def search(self, query: str, *, k: int | None = None, task: str = "default", as_of: float | None = None,
               budget_tokens: int | None = None, now: float | None = None) -> SearchResult:
        """Retrieve the memories most likely to help with `query`. `task` groups similar requests so that
        usefulness is learned per kind of task; `as_of` (unix time) asks about the past. `now` (unix time,
        default: the clock) is the moment recency is measured from, e.g. when replaying old conversations; memories
        recorded after `now` are not yet valid and are not returned."""
        if k is not None and k < 0:
            raise ValueError(f"k must be >= 0, not {k!r}")
        with self._lock:
            now_val = time.time() if now is None else float(now)
            cfg = self.config
            sel = cfg.selection
            top_k = sel.top_k if k is None else k
            pool_size = max(cfg.pool_size, top_k)

            if self._store is None:
                if not self._facts:
                    return SearchResult(search_id="", query=query)
                ctx = self._run_retrieve(query, pool_size=pool_size, top_k=top_k, budget_tokens=budget_tokens,
                                         task=task, as_of=as_of, now=now_val)
                sid = uuid.uuid4().hex[:12]
                self._pending[sid] = ctx
                if len(self._pending) > 1000:
                    self._pending.pop(next(iter(self._pending)))
                self._maybe_save_legacy()
                return SearchResult(sid, query, [self._as_hit(s) for s in ctx.selected], ctx.tokens_used)

            # SQLite path: sync, pre-warm query embedding outside write lock, then commit only dirty rows
            self._sync_if_stale()
            if not self._facts:
                return SearchResult(search_id="", query=query)
            pool, ms = self.backend.candidates(query, k=pool_size)
            pre_rev = self._synced_revision

            if not self.autosave:
                ctx = self._run_retrieve_with_pool(query, pool, ms, top_k=top_k, budget_tokens=budget_tokens,
                                                   pool_size=pool_size, task=task, as_of=as_of, now=now_val)
                sid = uuid.uuid4().hex[:12]
                self._pending[sid] = ctx
                if len(self._pending) > 1000:
                    self._pending.pop(next(iter(self._pending)))
                return SearchResult(sid, query, [self._as_hit(s) for s in ctx.selected], ctx.tokens_used)

            with self._store.write_transaction():
                db_rev = self._store.get_revision()
                if db_rev > self._synced_revision:
                    self._sync_from_db_locked()
                    if not self._facts:
                        return SearchResult(search_id="", query=query)
                    if self._synced_revision != pre_rev:
                        pool, ms = self.backend.candidates(query, k=pool_size)

                self.system.ledger.clear_dirty()
                ctx = self._run_retrieve_with_pool(query, pool, ms, top_k=top_k, budget_tokens=budget_tokens,
                                                   pool_size=pool_size, task=task, as_of=as_of, now=now_val)
                sid = uuid.uuid4().hex[:12]
                self._pending[sid] = ctx
                if len(self._pending) > 1000:
                    self._pending.pop(next(iter(self._pending)))

                dirty_ids, new_events = self.system.ledger.drain_dirty()
                dirty_recs = [self.system.ledger.records[i] for i in dirty_ids if i in self.system.ledger.records]
                new_rev = db_rev + 1
                self._store.upsert_states(dirty_recs, updated_rev=new_rev)
                self._store.append_events(new_events)
                self._store.save_pending_search(sid, ctx)
                self._store.set_meta("ledger_step", str(self.system.ledger.step))
                self._store.set_meta("revision", str(new_rev))
                self._synced_revision = new_rev
            return SearchResult(sid, query, [self._as_hit(s) for s in ctx.selected], ctx.tokens_used)

    def _run_retrieve(self, query: str, *, pool_size: int, top_k: int, budget_tokens: int | None,
                      task: str, as_of: float | None, now: float) -> Context:
        pool, ms = self.backend.candidates(query, k=pool_size)
        return self._run_retrieve_with_pool(query, pool, ms, top_k=top_k, budget_tokens=budget_tokens,
                                            pool_size=pool_size, task=task, as_of=as_of, now=now)

    def _run_retrieve_with_pool(self, query: str, pool: list[Any], ms: float, *, top_k: int,
                                budget_tokens: int | None, pool_size: int, task: str,
                                as_of: float | None, now: float) -> Context:
        cfg = self.config
        sel = cfg.selection
        if top_k != sel.top_k or budget_tokens is not None or pool_size != cfg.pool_size:
            sel = replace(sel, top_k=top_k,
                          budget_tokens=budget_tokens if budget_tokens is not None else sel.budget_tokens)
            self.system.cfg = replace(cfg, pool_size=pool_size, selection=sel)
        try:
            self._task_counter = max(self._task_counter, self.system.ledger.step) + 1
            return self.system.retrieve(self._task_counter, query, pool, task_class=task, now=now,
                                        as_of=as_of, pool_time_ms=ms)
        finally:
            self.system.cfg = cfg

    def _as_hit(self, candidate: ScoredCandidate) -> Hit:
        fact = self._facts.get(candidate.cand.fact_id)
        return Hit(candidate.cand.fact_id, candidate.text, round(candidate.prob, 4), round(candidate.cand.sim, 4),
                   candidate.state, candidate.reason, fact.source if fact else None, fact.time if fact else None)

    # ── feedback ───────────────────────────────────────────────────────────────
    def feedback(self, search_id: str, success: bool, *, used_ids: list[str] | None = None,
                 answer: str | None = None, replay: Callable[[list[Hit]], bool] | None = None) -> dict[str, float]:
        """Report how the task that used `search_id` went. `used_ids`: the memories you actually relied on
        (the strongest signal). `answer`: optional final answer text; memories containing it count as used.
        Returns the credit each served memory received. With `attribution.method="signals_loo"`, `replay`
        evaluates the same task with a reduced list of hits. Use an isolated, deterministic replay without
        live side effects. ReMem runs it synchronously while processing feedback.

        With SQLite storage, pending searches persist across restarts in `pending_searches`.

        This experimental feature was evaluated on LoCoMo with reference-graded outcomes and model citations over generated
        conversations. Performance with deployment outcomes is still an open question."""
        with self._lock:
            if replay is not None and self.config.attribution.method != "signals_loo":
                raise ValueError("replay requires attribution.method='signals_loo'")

            if self._store is None:
                ctx = self._pending.get(search_id)
                if ctx is None:
                    raise KeyError(f"unknown or already-used search_id {search_id!r}")
                atts = self._apply_feedback(ctx, success, used_ids=used_ids, answer=answer, replay=replay)
                del self._pending[search_id]
                self._maybe_save_legacy()
                return {fid: round(a.credit, 3) for fid, a in atts.items()}

            if not self.autosave:
                ctx = self._pending.get(search_id) or self._store.get_pending_search(search_id)
                if ctx is None:
                    raise KeyError(f"unknown or already-used search_id {search_id!r}")
                atts = self._apply_feedback(ctx, success, used_ids=used_ids, answer=answer, replay=replay)
                self._pending.pop(search_id, None)
                return {fid: round(a.credit, 3) for fid, a in atts.items()}

            with self._store.write_transaction():
                db_rev = self._store.get_revision()
                if db_rev > self._synced_revision:
                    self._sync_from_db_locked()

                # Check durable pending_searches (source of truth across processes and restarts)
                ctx = self._store.get_pending_search(search_id)
                if ctx is None:
                    self._pending.pop(search_id, None)
                    raise KeyError(f"unknown or already-used search_id {search_id!r}")

                self.system.ledger.clear_dirty()
                atts = self._apply_feedback(ctx, success, used_ids=used_ids, answer=answer, replay=replay)
                self._pending.pop(search_id, None)
                self._store.delete_pending_search(search_id)

                dirty_ids, new_events = self.system.ledger.drain_dirty()
                dirty_recs = [self.system.ledger.records[i] for i in dirty_ids if i in self.system.ledger.records]
                new_rev = db_rev + 1
                self._store.upsert_states(dirty_recs, updated_rev=new_rev)
                self._store.append_events(new_events)
                self._store.set_meta("ledger_step", str(self.system.ledger.step))
                self._store.set_schema_state(self.system.detector.schema_state())
                self._store.set_meta("revision", str(new_rev))
                self._synced_revision = new_rev
            return {fid: round(a.credit, 3) for fid, a in atts.items()}

    def _apply_feedback(self, ctx: Context, success: bool, *, used_ids: list[str] | None,
                        answer: str | None, replay: Callable[[list[Hit]], bool] | None) -> dict[str, Any]:
        served = {s.cand.fact_id for s in ctx.selected}
        cited = [i for i in (used_ids or []) if i in served]
        answers = {"answer": answer} if answer else {}

        def replay_hits(selected: list[ScoredCandidate]) -> bool:
            assert replay is not None
            return replay([self._as_hit(item) for item in selected])

        return self.system.observe(ctx, AgentTrace(answer=answers, cited_ids=cited, tool_args={}),
                                   Outcome(success=bool(success)), replay=replay_hits if replay is not None else None)

    # ── inspection ─────────────────────────────────────────────────────────────
    def inspect(self, fact_id: str) -> dict[str, Any]:
        with self._lock:
            self._sync_if_stale()
            rec = self.system.ledger.get(fact_id)
            if rec is None:
                raise KeyError(f"unknown memory {fact_id!r}")
            if self._store is not None and fact_id not in self._events_loaded:
                rec.events = self._store.load_events_for_fact(fact_id, limit=MAX_EVENTS)
                self._events_loaded.add(fact_id)
            from remem.viz.ledger_cli import lifecycle
            led = self.system.ledger
            return {
                "id": rec.fact_id, "text": rec.original_text, "state": rec.state.value,
                "contribution_rate": round(led.contrib_rate(rec), 4), "shown": rec.n_retrieved,
                "credited": round(rec.n_credited, 3), "wasted": rec.n_wasted, "blamed": rec.n_blamed,
                "superseded_by": rec.superseded_by, "supersedes": rec.supersedes,
                "valid_from": rec.valid_from, "valid_to": rec.valid_to,
                "last_reason": rec.last_reason, "lifecycle": lifecycle(rec, led),
                "recent_events": [e.to_dict() for e in rec.events[-10:]],
            }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            self._sync_if_stale()
            led = self.system.ledger
            pending_count = self._store.count_pending_searches() if self._store is not None else len(self._pending)
            return {"memories": len(led.records), "states": led.state_counts(),
                    "served_tokens": led.served_tokens(), "pending_feedback": pending_count,
                    "path": str(self.path) if self.path else None}

    def list(self, state: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            self._sync_if_stale()
            recs = [r for r in self.system.ledger.records.values() if state is None or r.state.value == state.upper()]
            recs.sort(key=lambda r: -r.last_updated_step)
            return [{"id": r.fact_id, "state": r.state.value, "text": r.original_text, "shown": r.n_retrieved,
                     "credited": round(r.n_credited, 3)} for r in recs[:limit]]

    # ── persistence ────────────────────────────────────────────────────────────
    def save(self) -> None:
        if self.path is None:
            return
        with self._lock:
            if self._legacy_json:
                payload = self.system.ledger.to_dict()
                payload["schema"] = self.system.detector.schema_state()
                tmp = self.path / "ledger.json.tmp"
                tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
                tmp.replace(self.path / "ledger.json")
                (self.path / "config.json").write_text(json.dumps(to_dict(self.config), indent=1), encoding="utf-8")
                return
            if self._store is None:
                return
            with self._store.write_transaction():
                db_rev = self._store.get_revision()
                new_rev = db_rev + 1
                dirty_ids, new_events = self.system.ledger.drain_dirty()
                dirty_recs = [self.system.ledger.records[i] for i in dirty_ids if i in self.system.ledger.records]
                self._store.upsert_states(dirty_recs, updated_rev=new_rev)
                self._store.append_events(new_events)
                for sid, ctx in self._pending.items():
                    self._store.save_pending_search(sid, ctx)
                self._store.set_config(self.config)
                self._store.set_schema_state(self.system.detector.schema_state())
                self._store.set_meta("ledger_step", str(self.system.ledger.step))
                self._store.set_meta("embedder_key", self._emb_key)
                self._store.set_meta("revision", str(new_rev))
                self._synced_revision = new_rev

    def _maybe_save_legacy(self) -> None:
        if self.autosave and self._legacy_json:
            self.save()

    def _sync_if_stale(self) -> None:
        if self._store is None:
            return
        db_rev = self._store.get_revision()
        if db_rev > self._synced_revision:
            self._sync_from_db_locked()

    def _sync_from_db_locked(self) -> None:
        """Incrementally pull facts and modified memory_state rows committed by other processes."""
        assert self._store is not None
        db_rev = self._store.get_revision()
        new_fact_rows = self._store.load_facts_since(self._synced_fact_seq)
        changed_states = self._store.load_states_since(self._synced_revision)
        states_by_id = {rec.fact_id: rec for rec in changed_states}

        live = self.system.ledger
        det = self.system.detector
        fast_facts: list[StoredFact] = []
        fast_vecs: list[np.ndarray] = []
        fallback_facts: list[StoredFact] = []
        tail_facts: list[StoredFact] = []

        for seq, fact, vec, stored_key in new_fact_rows:
            self._synced_fact_seq = max(self._synced_fact_seq, seq)
            if fact.fact_id in self._facts:
                continue
            self._facts[fact.fact_id] = fact
            if fact.fact_id in states_by_id or fact.fact_id in live.records:
                if vec is not None and stored_key == self._emb_key and hasattr(self.backend, "ingest_with_vectors"):
                    fast_facts.append(fact)
                    fast_vecs.append(vec)
                else:
                    fallback_facts.append(fact)
            else:
                tail_facts.append(fact)

        if fast_facts:
            self.backend.ingest_with_vectors(fast_facts, np.vstack(fast_vecs))
        if fallback_facts:
            self.backend.ingest(fallback_facts)

        for rec in changed_states:
            live.records[rec.fact_id] = rec
            det.index_record(rec)
            if rec.superseded_by:
                for attr in rec.attribute_keys:
                    det.volatile_attrs.add(attr.lower())
            self._events_loaded.discard(rec.fact_id)

        if changed_states or new_fact_rows:
            live.mark_df_stale()

        db_step = self._store.get_ledger_step()
        live.step = max(live.step, db_step)
        self._task_counter = max(self._task_counter, live.step)
        saved_schema = self._store.get_schema_state()
        if saved_schema is not None:
            det.load_schema_state(saved_schema)

        for fact in tail_facts:
            self._ingest(fact, replay=True)

        self._synced_revision = db_rev

    def _load_sqlite(self) -> None:
        assert self._store is not None
        db_rev = self._store.get_revision()
        fact_rows = self._store.load_facts_since(0)
        state_rows = self._store.load_states_since(-1)
        states_by_id = {rec.fact_id: rec for rec in state_rows}

        live = self.system.ledger
        det = self.system.detector

        fast_facts: list[StoredFact] = []
        fast_vecs: list[np.ndarray] = []
        fallback_facts: list[StoredFact] = []
        tail_facts: list[StoredFact] = []

        for seq, fact, vec, stored_key in fact_rows:
            self._synced_fact_seq = max(self._synced_fact_seq, seq)
            self._facts[fact.fact_id] = fact
            if fact.fact_id in states_by_id:
                if vec is not None and stored_key == self._emb_key and hasattr(self.backend, "ingest_with_vectors"):
                    fast_facts.append(fact)
                    fast_vecs.append(vec)
                else:
                    fallback_facts.append(fact)
            else:
                tail_facts.append(fact)

        if fast_facts:
            self.backend.ingest_with_vectors(fast_facts, np.vstack(fast_vecs))
        if fallback_facts:
            self.backend.ingest(fallback_facts)

        for rec in state_rows:
            if rec.fact_id in self._facts:
                live.records[rec.fact_id] = rec
                det.index_record(rec)
                if rec.superseded_by:
                    for attr in rec.attribute_keys:
                        det.volatile_attrs.add(attr.lower())

        live.step = max(live.step, self._store.get_ledger_step())
        self._task_counter = live.step
        live.mark_df_stale()
        saved_schema = self._store.get_schema_state()
        if saved_schema is not None:
            det.load_schema_state(saved_schema)

        live.clear_dirty()
        for fact in tail_facts:
            self._ingest(fact, replay=True)

        # Persist initial config or replayed tail rows (if any) without touching unmodified rows
        has_config = self._store.get_config() is not None
        if tail_facts or not has_config:
            self.save()
        else:
            self._synced_revision = db_rev

    def _load_legacy_json(self) -> None:
        assert self.path is not None
        facts_path = self.path / "facts.jsonl"
        ledger_path = self.path / "ledger.json"
        saved_raw = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else None
        saved = MemoryLedger.from_dict(saved_raw) if saved_raw is not None else None
        saved_schema = saved_raw.get("schema") if isinstance(saved_raw, dict) else None
        tail = []
        if facts_path.exists():
            for line in facts_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    d = json.loads(line)
                    d["entities"], d["attribute_keys"] = tuple(d["entities"]), tuple(d["attribute_keys"])
                    d["confirmed_updates"] = tuple(tuple(pair) for pair in d.get("confirmed_updates", ()))
                    fact = StoredFact(**d)
                    if saved is not None and fact.fact_id in saved.records:
                        self._ingest(fact, replay=True)
                    else:
                        tail.append(fact)
        if saved is not None:
            live = self.system.ledger
            for fid, rec in saved.records.items():
                if fid in live.records:
                    live.records[fid] = rec
                    self.system.detector.index_record(rec)
            self.system.detector.volatile_attrs = {attr.lower() for rec in live.records.values() if rec.superseded_by
                                                   for attr in rec.attribute_keys}
            self.system.detector.load_schema_state(saved_schema)
            live.step = max(live.step, saved.step)
            self._task_counter = live.step
        # Facts may have been appended after the last snapshot (e.g. with autosave disabled).
        for fact in tail:
            self._ingest(fact, replay=True)
        if self.autosave:
            self.save()


__all__ = ["ReMem", "SearchResult", "Hit", "default_config", "MemState"]
