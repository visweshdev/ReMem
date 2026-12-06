"""High-level API, persistence, MCP tool functions and vector-store backends."""

import importlib.util
import sys
import time
from dataclasses import replace

import pytest

from remem import ReMem
from remem.api import default_config

DAY = 86400.0


def _billing(m):
    old = m.add("The billing service exposes API version v1.", entity="billing", attribute="api_version",
                when=time.time() - 30 * DAY)
    note = m.add("Notes: someone asked which API version billing exposes; nothing decided.",
                 entity="billing", attribute="api_version", role="note")
    new = m.add("The billing service migrated and now exposes API version v2.", entity="billing", attribute="api_version",
                update="replace")
    return old, note, new


def test_api_supersedes_learns_and_persists(tmp_path, embedder):
    m = ReMem(tmp_path, embedder=embedder)
    old, note, new = _billing(m)
    assert m.inspect(old)["state"] == "INVALIDATED" and m.inspect(old)["superseded_by"] == new
    for _ in range(7):
        r = m.search("Which API version does billing expose?", task="api")
        m.feedback(r.search_id, True, used_ids=[h.id for h in r.items if "v2" in h.text])
    assert [h.id for h in r.items][0] == new
    assert m.inspect(note)["state"] == "LOW_VALUE"
    credited = m.inspect(new)["credited"]
    m2 = ReMem(tmp_path, embedder=embedder)                       # reload from disk
    assert m2.stats()["memories"] == 3
    assert m2.inspect(old)["state"] == "INVALIDATED" and m2.inspect(note)["state"] == "LOW_VALUE"
    assert m2.inspect(new)["credited"] == credited
    assert m2.search("Which API version does billing expose?", task="api").items[0].id == new


def test_api_validates_input_and_feedback_ids(embedder):
    m = ReMem(None, embedder=embedder)
    with pytest.raises(ValueError):
        m.add("   ")
    assert m.search("anything").items == []
    m.add("The payments service is hosted in region eu-west-1.")
    r = m.search("payments region")
    m.feedback(r.search_id, True)
    with pytest.raises(KeyError):
        m.feedback(r.search_id, True)                             # each search gets one feedback
    with pytest.raises(KeyError):
        m.inspect("nope")


def test_public_feedback_replay_corrects_a_noisy_citation(embedder):
    config = default_config()
    config = replace(config, attribution=replace(config.attribution, method="signals_loo"))
    memory = ReMem(config=config, embedder=embedder)
    policy = memory.add("Billing refund queue is oak.")
    example = memory.add("Sample billing refund queue used in a training exercise is oak.")
    result = memory.search("Billing refund queue")
    assert {hit.id for hit in result.items} == {policy, example}

    def replay(hits):
        return any(hit.id == policy for hit in hits)

    credit = memory.feedback(result.search_id, True, used_ids=[example], answer="oak", replay=replay)
    assert credit == {policy: 1.0, example: 0.4}


def test_historical_query_returns_superseded_fact(embedder):
    m = ReMem(None, embedder=embedder)
    t0 = time.time() - 60 * DAY
    old = m.add("The billing service exposes API version v1.", entity="billing", attribute="api_version", when=t0)
    m.add("The billing service exposes API version v2.", entity="billing", attribute="api_version", when=t0 + 30 * DAY)
    past = m.search("Which API version does billing expose?", as_of=t0 + 10 * DAY)
    assert [h.id for h in past.items] == [old]


def test_mcp_tool_functions(tmp_path, monkeypatch):
    import remem.mcp_server as srv
    monkeypatch.setenv("REMEM_PATH", str(tmp_path / "store"))
    monkeypatch.setattr(srv, "_mem", None)
    monkeypatch.setattr(srv, "_unreported", {})
    monkeypatch.setenv("REMEM_AUTO_FEEDBACK", "0")
    srv.memory_remember("The billing service exposes API version v1.", "billing", "api_version")
    new = srv.memory_remember("The billing service migrated and now exposes API version v2.", "billing", "api_version",
                              is_update=True)["id"]
    rec = srv.memory_recall("Which API version does billing expose?", "api")
    assert rec["items"][0]["id"] == new
    assert srv.memory_feedback(rec["search_id"], True, [new])["credit"][new] >= 0.5
    assert srv.memory_inspect(new)["credited"] >= 0.5
    assert srv.memory_stats()["states"]["INVALIDATED"] == 1
    assert {m["id"] for m in srv.memory_list(state="ACTIVE")} == {new}


@pytest.mark.skipif(importlib.util.find_spec("mcp") is None, reason="mcp not installed")
def test_mcp_server_registers_tools():
    import asyncio

    from remem.mcp_server import build_server
    names = {t.name for t in asyncio.run(build_server().list_tools())}
    assert names == {"remember", "recall", "feedback", "inspect", "list_memories", "stats"}


@pytest.mark.parametrize("backend", ["FaissBackend", "ChromaBackend"])
def test_vector_store_backends_match_the_builtin_ranking(backend, embedder):
    module = {"FaissBackend": "faiss", "ChromaBackend": "chromadb"}[backend]
    if importlib.util.find_spec(module) is None:
        pytest.skip(f"{module} not installed")
    try:
        importlib.import_module(module)
    except ImportError as exc:
        if module == "faiss" and sys.platform == "win32" and "DLL load failed" in str(exc):
            pytest.skip(f"Faiss native DLL unavailable: {exc}")
        raise
    import remem.backends as b
    from remem.backends import StoredFact, VectorBackend
    facts = [StoredFact(f"fact_{i}", t, float(i)) for i, t in enumerate([
        "The payments service is hosted in region eu-west-1.", "Team lunch moved to Thursday.",
        "The billing service is hosted in region us-east-1.", "Search runs on API version v3."])]
    ref, other = VectorBackend(embedder), getattr(b, backend)(embedder)
    ref.ingest(facts)
    other.ingest(facts)
    q = "Which region does payments deploy to?"
    # top 2 only: the remaining facts tie at similarity 0 and backends may order ties differently
    assert [c.fact_id for c in other.candidates(q, k=2)[0]] == [c.fact_id for c in ref.candidates(q, k=2)[0]]


def test_library_supersedes_state_facts_but_keeps_preferences(embedder):
    m = ReMem(None, embedder=embedder)
    a = m.add("Alice lives in Paris.", entity="alice", attribute="city")
    b = m.add("Alice lives in Berlin.", entity="alice", attribute="city", update="replace")
    p1 = m.add("Alice likes chess.", entity="alice", attribute="hobby", role="preference")
    p2 = m.add("Alice likes hiking.", entity="alice", attribute="hobby", role="preference", update="replace")
    assert m.inspect(a)["state"] == "INVALIDATED" and m.inspect(a)["superseded_by"] == b
    assert m.inspect(p1)["state"] == "ACTIVE" and m.inspect(p2)["state"] == "ACTIVE"


def test_mcp_implicit_feedback(tmp_path, monkeypatch):
    import remem.mcp_server as srv
    monkeypatch.setenv("REMEM_PATH", str(tmp_path / "store"))
    monkeypatch.setattr(srv, "_mem", None)
    monkeypatch.setattr(srv, "_unreported", {})
    old = srv.memory_remember("The billing service exposes API version v1.", "billing", "api_version")["id"]
    first = srv.memory_recall("Which API version does billing expose?", "api")
    # a correction of a served state fact counts as a failure blamed on it
    out = srv.memory_remember("Billing now exposes API version v2.", "billing", "api_version", is_update=True)
    fb = out["implicit_feedback"][0]
    assert fb["search_id"] == first["search_id"] and fb["blamed"] == [old] and not fb["success"]
    assert srv.memory_inspect(old)["blamed"] == 1.0
    # an unreported recall followed by another recall for the same task counts as a success
    second = srv.memory_recall("Which API version does billing expose?", "api")
    third = srv.memory_recall("billing API version?", "api")
    assert third["implicit_feedback"] == [{"search_id": second["search_id"], "success": True,
                                           "used": [h["id"] for h in second["items"]],
                                           "reason": "no correction before the next recall for this task"}]
    assert srv.memory_inspect(out["id"])["credited"] >= 0.5 and srv.memory_inspect(out["id"])["wasted"] == 0
    # explicit feedback is never double-counted; the switch turns inference off
    srv.memory_feedback(third["search_id"], True)
    assert "implicit_feedback" not in srv.memory_recall("billing API version?", "api")
    monkeypatch.setenv("REMEM_AUTO_FEEDBACK", "0")
    assert "implicit_feedback" not in srv.memory_recall("billing API version?", "api")


def test_mcp_auto_feedback_does_not_demote_active_memories(tmp_path, monkeypatch):
    import remem.mcp_server as srv
    monkeypatch.setenv("REMEM_PATH", str(tmp_path / "store"))
    monkeypatch.setenv("REMEM_AUTO_FEEDBACK", "1")
    monkeypatch.setattr(srv, "_mem", None)
    monkeypatch.setattr(srv, "_unreported", {})
    fid = srv.memory_remember("The billing service exposes API version v2.", "billing", "api_version")["id"]
    last = None
    for _ in range(20):
        last = srv.memory_recall("Which API version does billing expose?", "api")
    info = srv.memory_inspect(fid)
    assert info["state"] == "ACTIVE"
    assert info["wasted"] == 0 and info["credited"] > 0.0
    assert [item["id"] for item in last["items"]] == [fid]


def test_list_like_state_fact_warns(embedder):
    import warnings

    from remem.api import ReMem
    m = ReMem(embedder=embedder)
    m.add("The cache layer uses Redis.", entity="cache", attribute="backend")
    with pytest.warns(UserWarning, match="additional value"):
        m.add("The cache layer also uses Memcached.", entity="cache", attribute="backend", update="replace")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m.add("The cache layer switched to Valkey.", entity="cache", attribute="backend", update="replace")


def test_failure_feedback_with_used_ids_blames_and_invalidates_stale_fact(embedder):
    m = ReMem(None, embedder=embedder)
    old = m.add("The billing service exposes API version v1.", entity="billing", attribute="api_version", when=1 * DAY)
    new = m.add("The billing service exposes API version v2.", entity="billing", attribute="api_version", when=2 * DAY)
    assert m.inspect(old)["state"] == "ACTIVE" and m.inspect(new)["state"] == "ACTIVE"
    res = m.search("Which API version does billing expose?", task="api", now=3 * DAY)
    assert old in {h.id for h in res.items}
    m.feedback(res.search_id, False, used_ids=[old])
    info = m.inspect(old)
    assert info["blamed"] == 1.0
    assert info["state"] == "INVALIDATED" and info["superseded_by"] == new
    assert m.inspect(new)["state"] == "ACTIVE" and m.inspect(new)["blamed"] == 0.0


def test_search_honors_zero_and_large_k(embedder):
    m = ReMem(None, embedder=embedder)
    with pytest.raises(ValueError, match="k must be >= 0"):
        m.search("billing", k=-1)
    for i in range(35):
        m.add(f"The billing service exposes region endpoint r{i}.", role="note")
    assert m.search("billing service region endpoint", k=0).items == []
    res = m.search("billing service region endpoint", k=35)
    assert len(res.items) == 35


def test_vector_backend_empty_and_zero_k(embedder):
    from remem.backends import StoredFact, VectorBackend
    backend = VectorBackend(embedder)
    assert backend.candidates("anything", k=5) == ([], 0.0)
    backend.ingest([])
    assert backend.candidates("anything", k=5) == ([], 0.0)
    backend.ingest([StoredFact("f1", "Payments runs in eu-west-1.", 1.0)])
    assert backend.candidates("payments", k=0) == ([], 0.0)


@pytest.mark.skipif(importlib.util.find_spec("chromadb") is None, reason="chromadb not installed")
def test_persistent_chroma_backend_reopens_without_reingest_and_upserts(tmp_path, embedder):
    from remem.backends import ChromaBackend, StoredFact
    chroma_dir = str(tmp_path / "chroma")
    facts = [
        StoredFact("f1", "The payments service is hosted in region eu-west-1.", 10.0, ("payments",), ("region",)),
        StoredFact("f2", "The billing service is hosted in region us-east-1.", 20.0, ("billing",), ("region",)),
    ]
    first = ChromaBackend(embedder, path=chroma_dir, collection="persist_test")
    first.ingest(facts)

    reopened = ChromaBackend(embedder, path=chroma_dir, collection="persist_test")
    cands, _ = reopened.candidates("Which region does payments deploy to?", k=2)
    assert [c.fact_id for c in cands] == ["f1", "f2"]
    assert cands[0].entities == ("payments",) and cands[0].attribute_keys == ("region",) and cands[0].time == 10.0

    # Explicit re-ingest (even if local cache were cleared) uses upsert and remains idempotent.
    reopened.facts.clear()
    reopened.ingest(facts)
    cands2, _ = reopened.candidates("Which region does payments deploy to?", k=2)
    assert [c.fact_id for c in cands2] == ["f1", "f2"]


def test_add_normalizes_whitespace_only_entity_and_attribute(embedder):
    m = ReMem(None, embedder=embedder)
    f1 = m.add("The billing service exposes API version v1.", entity="   ", attribute="  ", when=1)
    f2 = m.add("The billing service exposes API version v2.", entity="   ", attribute="  ", when=2, update="replace")
    assert m._facts[f1].entities == () and m._facts[f1].attribute_keys == ()
    assert m._facts[f2].entities == () and m._facts[f2].attribute_keys == ()
    assert m.inspect(f1)["state"] == "ACTIVE"


def test_mcp_concurrent_calls(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    import remem.mcp_server as srv
    monkeypatch.setenv("REMEM_PATH", str(tmp_path / "store"))
    monkeypatch.setenv("REMEM_AUTO_FEEDBACK", "1")
    monkeypatch.setattr(srv, "_mem", None)
    monkeypatch.setattr(srv, "_unreported", {})

    def worker(i: int) -> None:
        srv.memory_remember(f"Service s{i} runs on version v1.", f"svc{i}", "version")
        task = f"explicit-{i}" if i % 2 == 0 else "shared"
        rec = srv.memory_recall(f"Service s{i} version?", task=task)
        if i % 2 == 0 and rec["search_id"]:
            srv.memory_feedback(rec["search_id"], True, [h["id"] for h in rec["items"][:1]])

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(worker, range(18)))
    assert srv.memory_stats()["memories"] == 18
