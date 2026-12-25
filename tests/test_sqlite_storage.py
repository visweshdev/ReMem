"""Tests for SQLite WAL storage, dirty-row search writes, migration, restart feedback, crash safety, and multi-process concurrency."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import time
import warnings
from dataclasses import asdict
from pathlib import Path

import pytest

from remem import ReMem, cli
from remem.config import to_dict
from remem.storage import DB_FILENAME, SCHEMA_VERSION, migrate_store

DAY = 86400.0
REPO_ROOT = str(Path(__file__).resolve().parents[1])


def test_sqlite_wal_schema_and_dirty_row_search_writes(tmp_path, embedder):
    store_dir = tmp_path / "wal_store"
    mem = ReMem(store_dir, embedder=embedder)
    for i in range(250):
        mem.add(f"Service svc_{i} handles workload bucket_{i} in region zone_{i % 5}.",
                entity=f"svc_{i}", attribute="bucket", when=1000.0 + i)

    db_path = store_dir / DB_FILENAME
    assert db_path.exists()
    conn = sqlite3.connect(str(db_path))
    try:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0].lower()
        assert mode == "wal"
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert {"facts", "memory_state", "events", "pending_searches", "schema_version", "meta"} <= tables
        assert conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0] == SCHEMA_VERSION
    finally:
        conn.close()

    # Perform one search and verify ONLY rows touched by that search were written (not all 250)
    changes_before = mem._store.conn.total_changes
    res = mem.search("Which workload does svc_42 handle?", k=5, task="ops", now=2000.0)
    changes_after = mem._store.conn.total_changes
    assert len(res.items) <= 5
    assert res.search_id

    conn = sqlite3.connect(str(db_path))
    try:
        cur_rev = int(conn.execute("SELECT value FROM meta WHERE key='revision'").fetchone()[0])
        updated_in_search = conn.execute(
            "SELECT COUNT(*) FROM memory_state WHERE updated_rev = ?", (cur_rev,)
        ).fetchone()[0]
    finally:
        conn.close()

    # pool_size default is 30; search must update <= 30 rows, nowhere near 250
    assert 1 <= updated_in_search <= mem.config.pool_size
    assert updated_in_search < 50
    # Total SQLite row changes (state upserts + events + 1 pending_search + 2 meta rows) << 250
    assert (changes_after - changes_before) < 60
    mem.close()


def test_feedback_works_after_restart_python_and_cli(tmp_path, embedder, capsys):
    store_dir = tmp_path / "restart_fb"
    mem = ReMem(store_dir, embedder=embedder)
    fid = mem.add("The billing service exposes API version v2.", entity="billing", attribute="api_version", when=10.0)
    note = mem.add("Notes: someone asked about billing API version.", role="note", when=11.0)
    res = mem.search("Which API version does billing expose?", k=2, task="api", now=20.0)
    sid = res.search_id
    assert sid
    mem.close()

    # Reopen in a fresh instance (simulating process restart) and submit feedback
    mem2 = ReMem(store_dir, embedder=embedder)
    assert mem2.stats()["pending_feedback"] == 1
    credit = mem2.feedback(sid, success=True, used_ids=[fid])
    assert credit[fid] >= 0.5
    assert mem2.inspect(fid)["credited"] >= 0.5
    assert mem2.inspect(note)["wasted"] == 1
    assert mem2.stats()["pending_feedback"] == 0
    with pytest.raises(KeyError):
        mem2.feedback(sid, success=True, used_ids=[fid])
    mem2.close()

    # CLI cross-invocation feedback
    cli_store = str(tmp_path / "cli_fb")
    assert cli.main(["--store", cli_store, "add", "Deploy cluster is west-2.", "--entity", "deploy", "--attribute", "cluster"]) == 0
    cli_fid = capsys.readouterr().out.strip()
    assert cli.main(["--store", cli_store, "search", "Which deploy cluster?"]) == 0
    out = capsys.readouterr().out
    sid_line = next(line for line in out.splitlines() if "search_id:" in line)
    cli_sid = sid_line.split("search_id:")[1].strip()
    assert cli.main(["--store", cli_store, "feedback", cli_sid, "--good", "--used", cli_fid]) == 0
    assert "recorded:" in capsys.readouterr().out
    assert cli.main(["--store", cli_store, "inspect", cli_fid]) == 0
    inspect_out = capsys.readouterr().out
    assert "credited" in inspect_out


def test_migrate_legacy_json_store_keeps_backup_and_matches_search_results(tmp_path, embedder, capsys):
    # Build a realistic legacy JSON store directly on disk
    legacy_dir = tmp_path / "legacy_store"
    legacy_dir.mkdir()
    mem_src = ReMem(None, embedder=embedder)
    t0 = 1_700_000_000.0
    old = mem_src.add("The billing service exposes API version v1.", entity="billing", attribute="api_version", when=t0)
    note = mem_src.add("Notes: someone asked which API version billing exposes; nothing decided.",
                       entity="billing", attribute="api_version", role="note", when=t0 + 1 * DAY)
    new = mem_src.add("The billing service migrated and now exposes API version v2.", entity="billing",
                      attribute="api_version", when=t0 + 5 * DAY, update="replace", source="user: billing is on v2")
    other = mem_src.add("The payments service runs in region eu-west-1.", entity="payments", attribute="region",
                        when=t0 + 2 * DAY)
    for _ in range(6):
        r = mem_src.search("Which API version does billing expose?", task="api", now=t0 + 10 * DAY)
        mem_src.feedback(r.search_id, True, used_ids=[new])

    # Write legacy JSON files
    (legacy_dir / "facts.jsonl").write_text(
        "".join(json.dumps(asdict(f)) + "\n" for f in mem_src._facts.values()), encoding="utf-8"
    )
    payload = mem_src.system.ledger.to_dict()
    payload["schema"] = mem_src.system.detector.schema_state()
    (legacy_dir / "ledger.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    (legacy_dir / "config.json").write_text(json.dumps(to_dict(mem_src.config), indent=1), encoding="utf-8")

    # Query the legacy JSON store before migration (autosave=False so we don't mutate the snapshot)
    with pytest.warns(UserWarning, match="legacy JSON"):
        old_mem = ReMem(legacy_dir, embedder=embedder, autosave=False)
    queries = [
        ("Which API version does billing expose?", {"task": "api", "now": t0 + 20 * DAY}),
        ("Which API version does billing expose?", {"task": "api", "now": t0 + 20 * DAY, "as_of": t0 + 2 * DAY}),
        ("Which region does payments run in?", {"task": "ops", "now": t0 + 20 * DAY}),
    ]
    old_results = [
        [(h.id, h.text, h.score, h.similarity, h.state, h.source, h.time) for h in old_mem.search(q, **kw).items]
        for q, kw in queries
    ]
    old_states = {fid: old_mem.inspect(fid)["state"] for fid in (old, note, new, other)}
    old_mem.close()

    # Run one-command migration via CLI
    rc = cli.main(["migrate", str(legacy_dir)])
    assert rc == 0
    cli_out = capsys.readouterr().out
    assert "migrated 4 facts" in cli_out and "backup saved to" in cli_out
    assert (legacy_dir / DB_FILENAME).exists()

    backups = list(legacy_dir.glob("backup_json_*"))
    assert len(backups) == 1
    assert (backups[0] / "facts.jsonl").exists()
    assert (backups[0] / "ledger.json").exists()
    assert (backups[0] / "config.json").exists()

    # Migrating again fails cleanly
    assert cli.main(["migrate", str(legacy_dir)]) == 1
    capsys.readouterr()

    # Verify identical search results and states on the migrated SQLite store
    new_mem = ReMem(legacy_dir, embedder=embedder, autosave=False)
    new_results = [
        [(h.id, h.text, h.score, h.similarity, h.state, h.source, h.time) for h in new_mem.search(q, **kw).items]
        for q, kw in queries
    ]
    new_states = {fid: new_mem.inspect(fid)["state"] for fid in (old, note, new, other)}
    new_mem.close()

    assert new_results == old_results
    assert new_states == old_states
    assert new_states[old] == "INVALIDATED"
    assert new_states[note] == "LOW_VALUE"


def test_crash_safety_100_mid_write_kills_lose_no_committed_data(tmp_path, embedder):
    """Spawn a writer subprocess, hard-kill it mid-write 100 times, and verify zero committed data loss."""
    store_dir = tmp_path / "crash_store"
    # Pre-initialize store
    init_mem = ReMem(store_dir, embedder=embedder)
    init_mem.add("Anchor fact: billing lives in Dublin.", fact_id="anchor", entity="billing", attribute="city", when=1.0)
    init_mem.close()

    worker_code = """
import sys, time
sys.path.insert(0, sys.argv[1])
from remem import ReMem
from remem.offline import ConceptHashEmbedder

store_dir = sys.argv[2]
round_idx = int(sys.argv[3])
mem = ReMem(store_dir, embedder=ConceptHashEmbedder(256))
i = 0
while True:
    fid = f"r{round_idx}_f{i}"
    mem.add(f"Round {round_idx} item {i}: service s{i} uses endpoint e{i}.", fact_id=fid, when=100.0 + round_idx * 1000 + i)
    print(f"COMMIT:{fid}", flush=True)
    if i % 2 == 0:
        res = mem.search(f"service s{i} endpoint", k=3, task="crash", now=200000.0)
        print(f"SEARCH:{res.search_id}", flush=True)
    i += 1
"""
    committed_ids: set[str] = {"anchor"}
    committed_searches: list[str] = []

    for r in range(100):
        proc = subprocess.Popen(
            [sys.executable, "-c", worker_code, REPO_ROOT, str(store_dir), str(r)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert proc.stdout is not None
        got_commit = False
        try:
            # Wait for at least 1 committed write, then hard-kill while it is mid-write on the next iteration
            while True:
                line = proc.stdout.readline()
                if not line:
                    break
                line = line.strip()
                if line.startswith("COMMIT:"):
                    committed_ids.add(line.split("COMMIT:", 1)[1])
                    got_commit = True
                    # Brief tiny delay so the worker enters its next SQLite write transaction before kill
                    time.sleep(0.001)
                    proc.kill()
                    break
                elif line.startswith("SEARCH:"):
                    committed_searches.append(line.split("SEARCH:", 1)[1])
        finally:
            proc.kill()
            proc.wait(timeout=10)
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
        assert got_commit, f"worker round {r} failed to commit any fact before exit"

    # Verify SQLite integrity and ZERO lost committed facts across all 100 kills
    conn = sqlite3.connect(str(store_dir / DB_FILENAME))
    try:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        stored_ids = {row[0] for row in conn.execute("SELECT fact_id FROM facts").fetchall()}
        state_ids = {row[0] for row in conn.execute("SELECT fact_id FROM memory_state").fetchall()}
    finally:
        conn.close()

    missing_facts = committed_ids - stored_ids
    missing_states = committed_ids - state_ids
    assert not missing_facts, f"Lost committed facts after 100 kills: {missing_facts}"
    assert not missing_states, f"Lost committed states after 100 kills: {missing_states}"

    reopened = ReMem(store_dir, embedder=embedder)
    assert reopened.stats()["memories"] >= len(committed_ids)
    assert reopened.inspect("anchor")["text"] == "Anchor fact: billing lives in Dublin."
    reopened.close()


def test_two_processes_concurrent_writers_lose_no_updates(tmp_path, embedder):
    """Run two separate OS processes concurrently writing facts, searches, and feedback to one store."""
    store_dir = tmp_path / "two_proc_store"
    init_mem = ReMem(store_dir, embedder=embedder)
    shared_id = init_mem.add("The shared billing service runs on API version v2.", fact_id="shared_fact",
                             entity="billing", attribute="api_version", when=1.0)
    init_mem.close()

    worker_code = """
import sys
sys.path.insert(0, sys.argv[1])
from remem import ReMem
from remem.offline import ConceptHashEmbedder

store_dir = sys.argv[2]
worker_id = sys.argv[3]
n_writes = int(sys.argv[4])
mem = ReMem(store_dir, embedder=ConceptHashEmbedder(256))
try:
    for i in range(n_writes):
        mem.add(f"Worker {worker_id} fact {i}: module m_{worker_id}_{i} uses port {8000 + i}.",
                fact_id=f"{worker_id}_{i}", entity=f"mod_{worker_id}_{i}", attribute="port", when=100.0 + i)
        if i % 4 == 0:
            res = mem.search("Which API version does the shared billing service run on?", k=3, task="billing", now=500.0)
            used = [h.id for h in res.items if h.id == "shared_fact"]
            assert used == ["shared_fact"], f"shared_fact missing in search hits: {res.items}"
            mem.feedback(res.search_id, success=True, used_ids=["shared_fact"])
finally:
    mem.close()
"""
    n_writes = 32
    expected_feedbacks_per_worker = len(range(0, n_writes, 4))  # 8 feedbacks each = 16 total

    p1 = subprocess.Popen(
        [sys.executable, "-c", worker_code, REPO_ROOT, str(store_dir), "w1", str(n_writes)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    p2 = subprocess.Popen(
        [sys.executable, "-c", worker_code, REPO_ROOT, str(store_dir), "w2", str(n_writes)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    out1, err1 = p1.communicate(timeout=60)
    out2, err2 = p2.communicate(timeout=60)
    assert p1.returncode == 0, f"worker 1 failed:\nstdout={out1}\nstderr={err1}"
    assert p2.returncode == 0, f"worker 2 failed:\nstdout={out2}\nstderr={err2}"

    conn = sqlite3.connect(str(store_dir / DB_FILENAME))
    try:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    finally:
        conn.close()

    reopened = ReMem(store_dir, embedder=embedder)
    assert reopened.stats()["memories"] == 1 + 2 * n_writes
    for w in ("w1", "w2"):
        for i in range(n_writes):
            assert reopened.inspect(f"{w}_{i}")["state"] == "ACTIVE"

    shared_info = reopened.inspect(shared_id)
    assert shared_info["shown"] == 2 * expected_feedbacks_per_worker
    assert shared_info["credited"] >= 2 * expected_feedbacks_per_worker * 0.5
    reopened.close()


def test_default_embedder_warns_and_explicit_embedder_is_silent(tmp_path, embedder):
    with pytest.warns(UserWarning, match="SentenceTransformerEmbedder"):
        m1 = ReMem(tmp_path / "warn_store")
    m1.close()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m2 = ReMem(tmp_path / "quiet_store", embedder=embedder)
        m2.close()


def test_migrate_store_python_api_errors_on_missing_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        migrate_store(tmp_path / "does_not_exist")
