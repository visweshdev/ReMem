"""SQLite WAL storage backend for ReMem stores, plus legacy JSON migration.

Tables in `<store>/remem.db`:
    schema_version    integer schema version + timestamp
    meta              store-level config, ledger step, schema-learning state, monotonic revision
    facts             immutable facts + optional cached float32 embeddings
    memory_state      per-memory mutable state, statistics, validity, updated_rev
    events            append-only lifecycle events (indexed by fact_id)
    pending_searches  searches awaiting feedback (survive restarts)
"""

from __future__ import annotations

import json
import random
import shutil
import sqlite3
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from remem.backends.base import StoredFact
from remem.config import SystemConfig, from_dict, to_dict
from remem.ledger import MAX_EVENTS, MemoryLedger
from remem.types import Candidate, ClassStats, Context, LifecycleEvent, MemoryRecord, MemState, ScoredCandidate

SCHEMA_VERSION = 1
DB_FILENAME = "remem.db"
MAX_PENDING_SEARCHES = 1000

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY,
    applied_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS facts (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    fact_id TEXT NOT NULL UNIQUE,
    text TEXT NOT NULL,
    time REAL NOT NULL,
    entities TEXT NOT NULL,
    attribute_keys TEXT NOT NULL,
    confidence REAL NOT NULL,
    origin TEXT NOT NULL,
    session_id TEXT NOT NULL,
    semantic_role TEXT NOT NULL,
    update_policy TEXT NOT NULL,
    source TEXT,
    confirmed_updates TEXT NOT NULL,
    embedding BLOB,
    embedder_key TEXT
);

CREATE TABLE IF NOT EXISTS memory_state (
    fact_id TEXT PRIMARY KEY,
    text TEXT NOT NULL,
    original_text TEXT NOT NULL,
    tokens INTEGER NOT NULL,
    original_tokens INTEGER NOT NULL,
    created_step INTEGER NOT NULL,
    time REAL NOT NULL,
    confidence REAL NOT NULL,
    entities TEXT NOT NULL,
    attribute_keys TEXT NOT NULL,
    semantic_role TEXT NOT NULL,
    update_policy TEXT NOT NULL,
    state TEXT NOT NULL,
    valid_from REAL NOT NULL,
    valid_to REAL,
    superseded_by TEXT,
    supersedes TEXT NOT NULL,
    contradictions INTEGER NOT NULL,
    n_pooled INTEGER NOT NULL,
    n_retrieved INTEGER NOT NULL,
    n_credited REAL NOT NULL,
    n_wasted INTEGER NOT NULL,
    n_blamed REAL NOT NULL,
    n_success_ctx INTEGER NOT NULL,
    n_fail_ctx INTEGER NOT NULL,
    last_retrieved_step INTEGER,
    last_credit_step INTEGER,
    last_updated_step INTEGER NOT NULL,
    classes TEXT NOT NULL,
    last_reason TEXT NOT NULL,
    last_utility REAL,
    updated_rev INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_memory_state_updated_rev ON memory_state(updated_rev);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fact_id TEXT NOT NULL,
    step INTEGER NOT NULL,
    kind TEXT NOT NULL,
    detail TEXT NOT NULL,
    utility REAL
);

CREATE INDEX IF NOT EXISTS idx_events_fact_id ON events(fact_id, id);

CREATE TABLE IF NOT EXISTS pending_searches (
    search_id TEXT PRIMARY KEY,
    task_id INTEGER NOT NULL,
    query TEXT NOT NULL,
    task_class TEXT NOT NULL,
    as_of REAL,
    budget_tokens INTEGER,
    tokens_used INTEGER NOT NULL,
    latency_ms REAL NOT NULL,
    pool_size INTEGER NOT NULL,
    selected_json TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_pending_searches_created_at ON pending_searches(created_at);
"""


def embedder_key(embedder: Any) -> str:
    """Stable identifier for an embedder so cached vectors are reused only when compatible."""
    cls = type(embedder)
    model = getattr(embedder, "model_name", getattr(embedder, "model", ""))
    dim = getattr(embedder, "dim", 0)
    return f"{cls.__module__}.{cls.__qualname__}:{model}:{dim}"


def is_legacy_json_store(path: Path) -> bool:
    """True when `path` holds a pre-SQLite JSON store and no `remem.db` yet."""
    if (path / DB_FILENAME).exists():
        return False
    return (path / "facts.jsonl").exists() or (path / "ledger.json").exists()


def _encode_vec(vec: list[float] | np.ndarray | None) -> bytes | None:
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32)
    return arr.tobytes()


def _decode_vec(blob: bytes | None) -> np.ndarray | None:
    if blob is None:
        return None
    return np.frombuffer(blob, dtype=np.float32).copy()


def _serialize_selected(selected: list[ScoredCandidate]) -> str:
    rows = []
    for sc in selected:
        c = sc.cand
        rows.append({
            "cand": {
                "fact_id": c.fact_id,
                "text": c.text,
                "tokens": c.tokens,
                "time": c.time,
                "sim": c.sim,
                "base_rank": c.base_rank,
                "confidence": c.confidence,
                "entities": list(c.entities),
                "attribute_keys": list(c.attribute_keys),
                "source": c.source,
                "meta": c.meta,
            },
            "utility": sc.utility,
            "prob": sc.prob,
            "components": sc.components,
            "state": sc.state,
            "text": sc.text,
            "tokens": sc.tokens,
            "features": sc.features,
            "reason": sc.reason,
        })
    return json.dumps(rows)


def _deserialize_selected(raw: str) -> list[ScoredCandidate]:
    rows = json.loads(raw)
    out: list[ScoredCandidate] = []
    for item in rows:
        cd = item["cand"]
        cand = Candidate(
            fact_id=cd["fact_id"],
            text=cd["text"],
            tokens=int(cd["tokens"]),
            time=float(cd["time"]),
            sim=float(cd["sim"]),
            base_rank=int(cd["base_rank"]),
            confidence=float(cd.get("confidence", 1.0)),
            entities=tuple(cd.get("entities", ())),
            attribute_keys=tuple(cd.get("attribute_keys", ())),
            source=str(cd.get("source", "")),
            meta=dict(cd.get("meta", {})),
        )
        out.append(ScoredCandidate(
            cand=cand,
            utility=float(item["utility"]),
            prob=float(item["prob"]),
            components={str(k): float(v) for k, v in item.get("components", {}).items()},
            state=str(item["state"]),
            text=str(item["text"]),
            tokens=int(item["tokens"]),
            features=[float(x) for x in item.get("features", [])],
            reason=str(item.get("reason", "")),
        ))
    return out


def _record_from_row(row: tuple[Any, ...]) -> MemoryRecord:
    classes_raw = json.loads(row[28])
    return MemoryRecord(
        fact_id=row[0],
        text=row[1],
        original_text=row[2],
        tokens=int(row[3]),
        original_tokens=int(row[4]),
        created_step=int(row[5]),
        time=float(row[6]),
        confidence=float(row[7]),
        entities=tuple(json.loads(row[8])),
        attribute_keys=tuple(json.loads(row[9])),
        semantic_role=str(row[10]),
        update_policy=str(row[11]),
        state=MemState(row[12]),
        valid_from=float(row[13]),
        valid_to=None if row[14] is None else float(row[14]),
        superseded_by=row[15],
        supersedes=list(json.loads(row[16])),
        contradictions=int(row[17]),
        n_pooled=int(row[18]),
        n_retrieved=int(row[19]),
        n_credited=float(row[20]),
        n_wasted=int(row[21]),
        n_blamed=float(row[22]),
        n_success_ctx=int(row[23]),
        n_fail_ctx=int(row[24]),
        last_retrieved_step=None if row[25] is None else int(row[25]),
        last_credit_step=None if row[26] is None else int(row[26]),
        last_updated_step=int(row[27]),
        classes={k: ClassStats(**v) for k, v in classes_raw.items()},
        events=[],
        last_reason=str(row[29]),
        last_utility=None if row[30] is None else float(row[30]),
    )


def _record_to_params(rec: MemoryRecord, updated_rev: int) -> tuple[Any, ...]:
    return (
        rec.fact_id,
        rec.text,
        rec.original_text,
        rec.tokens,
        rec.original_tokens,
        rec.created_step,
        rec.time,
        rec.confidence,
        json.dumps(list(rec.entities)),
        json.dumps(list(rec.attribute_keys)),
        rec.semantic_role,
        rec.update_policy,
        rec.state.value,
        rec.valid_from,
        rec.valid_to,
        rec.superseded_by,
        json.dumps(rec.supersedes),
        rec.contradictions,
        rec.n_pooled,
        rec.n_retrieved,
        rec.n_credited,
        rec.n_wasted,
        rec.n_blamed,
        rec.n_success_ctx,
        rec.n_fail_ctx,
        rec.last_retrieved_step,
        rec.last_credit_step,
        rec.last_updated_step,
        json.dumps({k: v.to_dict() for k, v in rec.classes.items()}),
        rec.last_reason,
        rec.last_utility,
        updated_rev,
    )


def _fact_from_row(row: tuple[Any, ...]) -> tuple[int, StoredFact, bytes | None, str | None]:
    confirmed_raw = json.loads(row[12])
    fact = StoredFact(
        fact_id=row[1],
        text=row[2],
        time=float(row[3]),
        entities=tuple(json.loads(row[4])),
        attribute_keys=tuple(json.loads(row[5])),
        confidence=float(row[6]),
        origin=str(row[7]),
        session_id=str(row[8]),
        semantic_role=str(row[9]),
        update_policy=str(row[10]),
        source=row[11],
        confirmed_updates=tuple((str(a), str(b)) for a, b in confirmed_raw),
    )
    return int(row[0]), fact, row[13], row[14]


_UPSERT_STATE_SQL = """
INSERT INTO memory_state (
    fact_id, text, original_text, tokens, original_tokens, created_step, time,
    confidence, entities, attribute_keys, semantic_role, update_policy, state,
    valid_from, valid_to, superseded_by, supersedes, contradictions, n_pooled,
    n_retrieved, n_credited, n_wasted, n_blamed, n_success_ctx, n_fail_ctx,
    last_retrieved_step, last_credit_step, last_updated_step, classes,
    last_reason, last_utility, updated_rev
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(fact_id) DO UPDATE SET
    text=excluded.text,
    original_text=excluded.original_text,
    tokens=excluded.tokens,
    original_tokens=excluded.original_tokens,
    created_step=excluded.created_step,
    time=excluded.time,
    confidence=excluded.confidence,
    entities=excluded.entities,
    attribute_keys=excluded.attribute_keys,
    semantic_role=excluded.semantic_role,
    update_policy=excluded.update_policy,
    state=excluded.state,
    valid_from=excluded.valid_from,
    valid_to=excluded.valid_to,
    superseded_by=excluded.superseded_by,
    supersedes=excluded.supersedes,
    contradictions=excluded.contradictions,
    n_pooled=excluded.n_pooled,
    n_retrieved=excluded.n_retrieved,
    n_credited=excluded.n_credited,
    n_wasted=excluded.n_wasted,
    n_blamed=excluded.n_blamed,
    n_success_ctx=excluded.n_success_ctx,
    n_fail_ctx=excluded.n_fail_ctx,
    last_retrieved_step=excluded.last_retrieved_step,
    last_credit_step=excluded.last_credit_step,
    last_updated_step=excluded.last_updated_step,
    classes=excluded.classes,
    last_reason=excluded.last_reason,
    last_utility=excluded.last_utility,
    updated_rev=excluded.updated_rev
"""

_SELECT_STATE_COLS = """
    fact_id, text, original_text, tokens, original_tokens, created_step, time,
    confidence, entities, attribute_keys, semantic_role, update_policy, state,
    valid_from, valid_to, superseded_by, supersedes, contradictions, n_pooled,
    n_retrieved, n_credited, n_wasted, n_blamed, n_success_ctx, n_fail_ctx,
    last_retrieved_step, last_credit_step, last_updated_step, classes,
    last_reason, last_utility
"""

_SELECT_FACT_COLS = """
    seq, fact_id, text, time, entities, attribute_keys, confidence, origin,
    session_id, semantic_role, update_policy, source, confirmed_updates,
    embedding, embedder_key
"""


class SQLiteStore:
    """Crash-safe, multi-process SQLite (WAL) store for ReMem."""

    def __init__(self, db_path: str | Path, *, busy_timeout_ms: int = 30_000) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._busy_timeout_ms = busy_timeout_ms
        self._conn = sqlite3.connect(
            str(self.db_path),
            timeout=busy_timeout_ms / 1000.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self._configure()
        self._init_schema()

    @property
    def conn(self) -> sqlite3.Connection:
        return self._conn

    def _configure(self) -> None:
        self._exec_retry(f"PRAGMA busy_timeout={self._busy_timeout_ms}")
        self._exec_retry("PRAGMA journal_mode=WAL")
        self._exec_retry("PRAGMA synchronous=NORMAL")
        self._exec_retry("PRAGMA temp_store=MEMORY")
        self._exec_retry("PRAGMA cache_size=-32000")
        self._exec_retry("PRAGMA wal_autocheckpoint=4000")

    def _exec_retry(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Cursor:
        deadline = time.monotonic() + self._busy_timeout_ms / 1000.0
        while True:
            try:
                return self._conn.execute(sql, params)
            except sqlite3.OperationalError as exc:
                msg = str(exc).lower()
                if ("locked" in msg or "busy" in msg) and time.monotonic() < deadline:
                    time.sleep(random.uniform(0.002, 0.02))
                    continue
                raise

    def _init_schema(self) -> None:
        statements = [stmt.strip() for stmt in _SCHEMA_SQL.split(";") if stmt.strip()]
        with self.write_transaction():
            for stmt in statements:
                self._conn.execute(stmt)
            row = self._conn.execute("SELECT MAX(version) FROM schema_version").fetchone()
            ver = row[0] if row else None
            if ver is None:
                self._conn.execute(
                    "INSERT INTO schema_version(version, applied_at) VALUES (?, ?)",
                    (SCHEMA_VERSION, time.time()),
                )
            elif int(ver) > SCHEMA_VERSION:
                raise ValueError(
                    f"Store schema_version {ver} is newer than supported version {SCHEMA_VERSION}"
                )
            self._conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('revision', '0')")
            self._conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('ledger_step', '0')")

    def close(self) -> None:
        try:
            self._conn.close()
        except sqlite3.Error:
            pass

    @contextmanager
    def write_transaction(self) -> Iterator[sqlite3.Connection]:
        """Acquire a serialized write lock (`BEGIN IMMEDIATE`) with busy retry."""
        self._exec_retry("BEGIN IMMEDIATE")
        try:
            yield self._conn
            self._conn.execute("COMMIT")
        except BaseException:
            try:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise

    # ── metadata ───────────────────────────────────────────────────────────────
    def get_meta(self, key: str) -> str | None:
        row = self._exec_retry("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return None if row is None else str(row[0])

    def set_meta(self, key: str, value: str) -> None:
        self._conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, value))

    def get_revision(self) -> int:
        val = self.get_meta("revision")
        return int(val) if val is not None else 0

    def get_ledger_step(self) -> int:
        val = self.get_meta("ledger_step")
        return int(val) if val is not None else 0

    def get_config(self) -> SystemConfig | None:
        raw = self.get_meta("config_json")
        if raw is None:
            return None
        return from_dict(SystemConfig, json.loads(raw))

    def set_config(self, config: SystemConfig) -> None:
        self.set_meta("config_json", json.dumps(to_dict(config)))

    def get_schema_state(self) -> dict[str, Any] | None:
        raw = self.get_meta("schema_state_json")
        return None if raw is None else json.loads(raw)

    def set_schema_state(self, state: dict[str, Any]) -> None:
        self.set_meta("schema_state_json", json.dumps(state))

    def get_schema_version(self) -> int:
        row = self._exec_retry("SELECT MAX(version) FROM schema_version").fetchone()
        return int(row[0]) if row and row[0] is not None else 0

    # ── facts ──────────────────────────────────────────────────────────────────
    def insert_fact(self, fact: StoredFact, vec: list[float] | np.ndarray | None, emb_key: str) -> int:
        cur = self._conn.execute(
            """
            INSERT INTO facts (
                fact_id, text, time, entities, attribute_keys, confidence, origin,
                session_id, semantic_role, update_policy, source, confirmed_updates,
                embedding, embedder_key
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fact.fact_id,
                fact.text,
                fact.time,
                json.dumps(list(fact.entities)),
                json.dumps(list(fact.attribute_keys)),
                fact.confidence,
                fact.origin,
                fact.session_id,
                fact.semantic_role,
                fact.update_policy,
                fact.source,
                json.dumps([list(pair) for pair in fact.confirmed_updates]),
                _encode_vec(vec),
                emb_key if vec is not None else None,
            ),
        )
        return int(cur.lastrowid or 0)

    def load_facts_since(self, min_seq: int = 0) -> list[tuple[int, StoredFact, np.ndarray | None, str | None]]:
        rows = self._exec_retry(
            f"SELECT {_SELECT_FACT_COLS} FROM facts WHERE seq > ? ORDER BY seq ASC",
            (min_seq,),
        ).fetchall()
        out: list[tuple[int, StoredFact, np.ndarray | None, str | None]] = []
        for row in rows:
            seq, fact, blob, emb_key = _fact_from_row(row)
            out.append((seq, fact, _decode_vec(blob), emb_key))
        return out

    def update_fact_embeddings(self, pairs: Iterable[tuple[str, list[float] | np.ndarray]], emb_key: str) -> None:
        self._conn.executemany(
            "UPDATE facts SET embedding = ?, embedder_key = ? WHERE fact_id = ?",
            [(_encode_vec(vec), emb_key, fid) for fid, vec in pairs],
        )

    # ── memory_state ───────────────────────────────────────────────────────────
    def upsert_states(self, records: Iterable[MemoryRecord], updated_rev: int) -> int:
        params = [_record_to_params(rec, updated_rev) for rec in records]
        if not params:
            return 0
        self._conn.executemany(_UPSERT_STATE_SQL, params)
        return len(params)

    def load_states_since(self, min_rev: int = -1) -> list[MemoryRecord]:
        if min_rev < 0:
            rows = self._exec_retry(f"SELECT {_SELECT_STATE_COLS} FROM memory_state").fetchall()
        else:
            rows = self._exec_retry(
                f"SELECT {_SELECT_STATE_COLS} FROM memory_state WHERE updated_rev > ?",
                (min_rev,),
            ).fetchall()
        return [_record_from_row(row) for row in rows]

    # ── events ─────────────────────────────────────────────────────────────────
    def append_events(self, events: Iterable[tuple[str, LifecycleEvent]]) -> int:
        params = [(fid, ev.step, ev.kind, ev.detail, ev.utility) for fid, ev in events]
        if not params:
            return 0
        self._conn.executemany(
            "INSERT INTO events(fact_id, step, kind, detail, utility) VALUES (?, ?, ?, ?, ?)",
            params,
        )
        return len(params)

    def load_events_for_fact(self, fact_id: str, *, limit: int | None = None) -> list[LifecycleEvent]:
        if limit is None:
            rows = self._exec_retry(
                "SELECT step, kind, detail, utility FROM events WHERE fact_id = ? ORDER BY id ASC",
                (fact_id,),
            ).fetchall()
        else:
            # Keep CREATED plus latest events, matching MemoryLedger semantics
            rows = self._exec_retry(
                "SELECT step, kind, detail, utility FROM events WHERE fact_id = ? ORDER BY id ASC",
                (fact_id,),
            ).fetchall()
            if len(rows) > limit:
                rows = [rows[0]] + rows[-(limit - 1) :]
        return [LifecycleEvent(int(r[0]), str(r[1]), str(r[2]), None if r[3] is None else float(r[3])) for r in rows]

    def load_all_events(self) -> dict[str, list[LifecycleEvent]]:
        rows = self._exec_retry(
            "SELECT fact_id, step, kind, detail, utility FROM events ORDER BY id ASC"
        ).fetchall()
        grouped: dict[str, list[LifecycleEvent]] = {}
        for fid, step, kind, detail, util in rows:
            lst = grouped.setdefault(str(fid), [])
            lst.append(LifecycleEvent(int(step), str(kind), str(detail), None if util is None else float(util)))
        for fid, lst in grouped.items():
            if len(lst) > MAX_EVENTS:
                grouped[fid] = [lst[0]] + lst[-(MAX_EVENTS - 1) :]
        return grouped

    # ── pending_searches ───────────────────────────────────────────────────────
    def save_pending_search(self, search_id: str, ctx: Context) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO pending_searches (
                search_id, task_id, query, task_class, as_of, budget_tokens,
                tokens_used, latency_ms, pool_size, selected_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                search_id,
                ctx.task_id,
                ctx.query,
                ctx.task_class,
                ctx.as_of,
                ctx.budget_tokens,
                ctx.tokens_used,
                ctx.latency_ms,
                ctx.pool_size,
                _serialize_selected(ctx.selected),
                time.time(),
            ),
        )
        # Bound pending_searches table size to prevent unbounded growth if feedback is never given
        self._conn.execute(
            """
            DELETE FROM pending_searches
            WHERE search_id IN (
                SELECT search_id FROM pending_searches
                ORDER BY created_at DESC, rowid DESC
                LIMIT -1 OFFSET ?
            )
            """,
            (MAX_PENDING_SEARCHES,),
        )

    def get_pending_search(self, search_id: str) -> Context | None:
        row = self._exec_retry(
            """
            SELECT task_id, query, task_class, as_of, budget_tokens,
                   tokens_used, latency_ms, pool_size, selected_json
            FROM pending_searches WHERE search_id = ?
            """,
            (search_id,),
        ).fetchone()
        if row is None:
            return None
        selected = _deserialize_selected(row[8])
        return Context(
            task_id=int(row[0]),
            query=str(row[1]),
            task_class=str(row[2]),
            as_of=None if row[3] is None else float(row[3]),
            selected=selected,
            scored=list(selected),
            budget_tokens=None if row[4] is None else int(row[4]),
            tokens_used=int(row[5]),
            latency_ms=float(row[6]),
            pool_size=int(row[7]),
        )

    def delete_pending_search(self, search_id: str) -> bool:
        cur = self._conn.execute("DELETE FROM pending_searches WHERE search_id = ?", (search_id,))
        return cur.rowcount > 0

    def count_pending_searches(self) -> int:
        row = self._exec_retry("SELECT COUNT(*) FROM pending_searches").fetchone()
        return int(row[0]) if row else 0

    # ── full ledger export (for dashboard / ledger_cli) ────────────────────────
    def load_ledger(self) -> MemoryLedger:
        led = MemoryLedger()
        led.step = self.get_ledger_step()
        events_by_fact = self.load_all_events()
        for rec in self.load_states_since(-1):
            rec.events = events_by_fact.get(rec.fact_id, [])
            led.records[rec.fact_id] = rec
        led.mark_df_stale()
        return led


def load_ledger_from_path(path: str | Path) -> MemoryLedger:
    """Load a MemoryLedger from either a store directory (SQLite or JSON), a `.db` file, or a `ledger.json`."""
    p = Path(path).expanduser()
    if p.is_dir():
        db = p / DB_FILENAME
        if db.exists():
            store = SQLiteStore(db)
            try:
                return store.load_ledger()
            finally:
                store.close()
        return MemoryLedger.load(p / "ledger.json")
    if p.suffix == ".db" or p.name == DB_FILENAME:
        store = SQLiteStore(p)
        try:
            return store.load_ledger()
        finally:
            store.close()
    return MemoryLedger.load(p)


def migrate_store(
    path: str | Path,
    *,
    backup_dir: str | Path | None = None,
    embedder: Any = None,
) -> dict[str, Any]:
    """Convert a legacy JSON store (`facts.jsonl`, `ledger.json`, `config.json`) to SQLite WAL (`remem.db`).

    Keeps a backup copy of all original JSON files before writing `remem.db`.
    Returns a summary dict with `db_path`, `backup_dir`, `facts`, `states`, `events`, and `schema_version`.
    """
    store_dir = Path(path).expanduser().resolve()
    if not store_dir.exists():
        raise FileNotFoundError(f"store directory does not exist: {store_dir}")
    db_path = store_dir / DB_FILENAME
    if db_path.exists():
        raise FileExistsError(f"SQLite store already exists at {db_path}")

    legacy_files = [name for name in ("facts.jsonl", "ledger.json", "config.json") if (store_dir / name).exists()]
    if not legacy_files:
        raise FileNotFoundError(f"no legacy JSON store files found in {store_dir}")

    # Create backup directory first
    if backup_dir is not None:
        bdir = Path(backup_dir).expanduser().resolve()
    else:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        bdir = store_dir / f"backup_json_{stamp}"
        counter = 1
        while bdir.exists():
            bdir = store_dir / f"backup_json_{stamp}_{counter}"
            counter += 1
    bdir.mkdir(parents=True, exist_ok=True)
    for name in legacy_files:
        shutil.copy2(store_dir / name, bdir / name)

    # Load through ReMem in legacy JSON mode so all replay/tail/schema logic runs identically
    from remem.api import ReMem

    legacy_mem = ReMem(store_dir, embedder=embedder, autosave=False, _allow_legacy_json=True)
    try:
        emb_k = embedder_key(legacy_mem.embedder)
        tmp_db = store_dir / f".{DB_FILENAME}.migrating"
        if tmp_db.exists():
            tmp_db.unlink()
        sql_store = SQLiteStore(tmp_db)
        try:
            facts_ordered = list(legacy_mem._facts.values())
            recs = list(legacy_mem.system.ledger.records.values())
            event_rows: list[tuple[str, LifecycleEvent]] = []
            for rec in recs:
                for ev in rec.events:
                    event_rows.append((rec.fact_id, ev))
            with sql_store.write_transaction():
                sql_store.set_config(legacy_mem.config)
                sql_store.set_schema_state(legacy_mem.system.detector.schema_state())
                sql_store.set_meta("embedder_key", emb_k)
                for fact in facts_ordered:
                    vec: Any = None
                    if hasattr(legacy_mem.backend, "vector_of"):
                        vec = legacy_mem.backend.vector_of(fact.fact_id)
                    if vec is None and hasattr(legacy_mem.backend, "store"):
                        vec = legacy_mem.backend.store.vecs.get(fact.fact_id)
                    sql_store.insert_fact(fact, vec, emb_k)
                sql_store.upsert_states(recs, updated_rev=1)
                sql_store.append_events(event_rows)
                sql_store.set_meta("ledger_step", str(legacy_mem.system.ledger.step))
                sql_store.set_meta("revision", "1")
            # Checkpoint WAL before atomic rename so the .db file is self-contained
            sql_store.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        finally:
            sql_store.close()
            for suffix in ("-wal", "-shm"):
                side = Path(str(tmp_db) + suffix)
                if side.exists():
                    side.unlink()
        tmp_db.replace(db_path)

        # Re-open in WAL mode to verify integrity
        verified = SQLiteStore(db_path)
        try:
            integrity = verified.conn.execute("PRAGMA integrity_check").fetchone()[0]
            if integrity != "ok":
                raise RuntimeError(f"SQLite integrity check failed after migration: {integrity}")
            schema_ver = verified.get_schema_version()
        finally:
            verified.close()
    finally:
        legacy_mem.close()

    return {
        "db_path": str(db_path),
        "backup_dir": str(bdir),
        "facts": len(facts_ordered),
        "states": len(recs),
        "events": len(event_rows),
        "schema_version": schema_ver,
        "backed_up_files": legacy_files,
    }


def fact_to_legacy_dict(fact: StoredFact) -> dict[str, Any]:
    return asdict(fact)
