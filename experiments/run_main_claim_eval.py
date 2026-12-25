"""Pre-registered multi-hundred-question evaluation harness for ReMem's main claim.

Protocol: docs/MAIN_CLAIM_PROTOCOL.md

Compares:
  - plain_search   cosine similarity over raw conversation turns
  - newest_fact    recency-first (retrieval mode) or newest-fact-per-key overwrite (QA mode)
  - remem          ReMem defaults (retrieval mode) or source-checked supersession (QA mode)
  - mem0           Mem0 (`mem0ai`) adapter when --include-mem0 is set

Computes overall and per-category metrics, paired bootstrap 95% confidence intervals (10,000 resamples),
and exact two-sided McNemar p-values on discordant pairs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.run_longmemeval import parse_date  # noqa: E402
from experiments.run_real_knowledge_update import (  # noqa: E402
    ANSWER_PROMPT,
    JUDGE_PROMPT,
    CachedLLM,
)
from remem.api import ReMem, default_config  # noqa: E402
from remem.backends import VectorBackend  # noqa: E402
from remem.extract import PROMPT, LLMUpdateChecker, parse_facts  # noqa: E402

BOOTSTRAP_SEED = 20261225
BOOTSTRAP_RESAMPLES = 10_000


def exact_mcnemar_pvalue(n10: int, n01: int) -> float:
    """Exact two-sided binomial McNemar p-value on discordant pairs (n10, n01)."""
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    # Sum binomial probabilities for i = 0..k using log-gamma for numerical stability at large n
    log_half_n = -n * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        log_c = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        tail += math.exp(log_c + log_half_n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_diff(
    a: list[int],
    b: list[int],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compute paired accuracy difference (a - b) in pp, 95% bootstrap CI, and exact McNemar p-value."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if len(arr_a) != len(arr_b):
        raise ValueError("paired arrays must have identical length")
    n = len(arr_a)
    if n == 0:
        return {"n": 0, "diff_pp": 0.0, "ci_low_pp": 0.0, "ci_high_pp": 0.0, "n10": 0, "n01": 0, "mcnemar_p": 1.0}
    diffs = arr_a - arr_b
    n10 = int(np.sum((arr_a == 1) & (arr_b == 0)))
    n01 = int(np.sum((arr_a == 0) & (arr_b == 1)))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = diffs[idx].mean(axis=1) * 100.0
    return {
        "n": n,
        "diff_pp": round(float(diffs.mean() * 100.0), 2),
        "ci_low_pp": round(float(np.percentile(means, 2.5)), 2),
        "ci_high_pp": round(float(np.percentile(means, 97.5)), 2),
        "n10": n10,
        "n01": n01,
        "mcnemar_p": round(exact_mcnemar_pvalue(n10, n01), 6),
    }


def _make_retrieval_memory(system: str, embedder: Any, k: int) -> ReMem:
    cfg = default_config(top_k=k)
    if system == "plain_search":
        cfg = replace(
            cfg,
            ranker="sim",
            outcome_feedback=False,
            selection=replace(cfg.selection, mode="rank_pack", guard_top=0, min_sim=0.0),
        )
    elif system == "remem":
        cfg = replace(
            cfg,
            selection=replace(cfg.selection, mode="cost_aware", top_k=k),
        )
    cfg = replace(cfg, pool_size=max(cfg.pool_size, 4 * k))
    return ReMem(None, embedder=embedder, backend=VectorBackend(embedder), config=cfg, autosave=False)


def _newest_fact_retrieval(
    turns: list[tuple[str, str, float, str, bool]],
    query: str,
    q_time: float,
    embedder: Any,
    k: int,
    pool_k: int,
) -> list[str]:
    """Newest-fact retrieval baseline: take top-pool_k by similarity (valid at q_time), rank newest first."""
    valid = [(fid, text, ts) for fid, text, ts, _sid, _ans in turns if ts <= q_time]
    if not valid:
        return []
    q_vec = np.asarray(embedder.embed_one(query), dtype=np.float32)
    mat = np.asarray([embedder.embed_one(text) for _fid, text, _ts in valid], dtype=np.float32)
    sims = mat @ q_vec
    top_n = min(pool_k, len(valid))
    order = sorted(range(len(valid)), key=lambda i: (-float(sims[i]), valid[i][0]))[:top_n]
    # Rank the similar candidates newest-first (recency/newest-fact baseline)
    order.sort(key=lambda i: (-valid[i][2], -float(sims[i]), valid[i][0]))
    return [valid[i][0] for i in order[:k]]


def _build_mem0_client(st_model: str, base_url: str, llm_model: str) -> Any:
    try:
        from mem0 import Memory
    except ImportError as exc:
        raise ImportError(
            "Mem0 comparison requires `mem0ai`: install with `pip install mem0ai`."
        ) from exc
    config = {
        "llm": {
            "provider": "openai",
            "config": {
                "model": llm_model,
                "temperature": 0.0,
                "openai_base_url": base_url,
                "api_key": os.environ.get("OPENAI_API_KEY", "ollama"),
            },
        },
        "embedder": {
            "provider": "huggingface",
            "config": {"model": st_model},
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {"path": tempfile.mkdtemp(prefix="remem_mem0_"), "on_disk": False},
        },
    }
    return Memory.from_config(config)


def evaluate_retrieval(
    instances: list[dict[str, Any]],
    embedder: Any,
    *,
    ks: tuple[int, ...] = (5, 10),
    systems: tuple[str, ...] = ("plain_search", "newest_fact", "remem"),
    log: Any = print,
) -> dict[str, Any]:
    """Judge-free retrieval evaluation across all selected LongMemEval questions."""
    kmax = max(ks)
    pool_k = max(30, 4 * kmax)
    per_q_hits: dict[str, dict[str, list[int]]] = {
        s: {f"turn_recall@{k}": [] for k in ks}
        | {f"session_recall@{k}": [] for k in ks}
        | {"newest_evidence@5": [], "stale_only@5": []}
        for s in systems
    }
    per_q_types: list[str] = []
    per_q_ids: list[str] = []
    latencies_ms: dict[str, list[float]] = {s: [] for s in systems}

    n = 0
    for inst in instances:
        qid = str(inst["question_id"])
        if qid.endswith("_abs"):
            continue
        n += 1
        qtype = str(inst["question_type"])
        per_q_types.append(qtype)
        per_q_ids.append(qid)
        answer_sessions = set(inst.get("answer_session_ids", []))
        q_time = parse_date(inst["question_date"]) if inst.get("question_date") else time.time()

        turns: list[tuple[str, str, float, str, bool]] = []
        evidence_ids: set[str] = set()
        evidence_times: dict[str, float] = {}
        session_of: dict[str, str] = {}
        for si, (sid, date, session) in enumerate(
            zip(inst["haystack_session_ids"], inst["haystack_dates"], inst["haystack_sessions"])
        ):
            ts = parse_date(date)
            for j, turn in enumerate(session):
                text = f"{turn['role']}: {turn['content']}".strip()[:4000]
                if len(text) < 8:
                    continue
                fid = f"{si}:{sid}::{j}"
                is_ans = bool(turn.get("has_answer"))
                turns.append((fid, text, ts, sid, is_ans))
                session_of[fid] = sid
                if is_ans:
                    evidence_ids.add(fid)
                    evidence_times[fid] = ts

        newest_ev_time = max(evidence_times.values()) if evidence_times else None
        newest_ev_ids = {fid for fid, t in evidence_times.items() if t == newest_ev_time} if newest_ev_time is not None else set()
        older_ev_ids = evidence_ids - newest_ev_ids

        if hasattr(embedder, "warm"):
            embedder.warm([t[1] for t in turns] + [inst["question"]])

        for system in systems:
            t0 = time.perf_counter()
            if system == "newest_fact":
                ids = _newest_fact_retrieval(turns, inst["question"], q_time, embedder, kmax, pool_k)
            else:
                mem = _make_retrieval_memory(system, embedder, kmax)
                for fid, text, ts, _sid, _is_ans in turns:
                    mem.add(text, when=ts, role="note", fact_id=fid)
                res = mem.search(inst["question"], k=kmax, now=q_time)
                ids = [h.id for h in res.items]
            latencies_ms[system].append((time.perf_counter() - t0) * 1000.0)

            for k in ks:
                top_ids = ids[:k]
                per_q_hits[system][f"turn_recall@{k}"].append(int(any(i in evidence_ids for i in top_ids)))
                per_q_hits[system][f"session_recall@{k}"].append(int(any(session_of[i] in answer_sessions for i in top_ids)))
            top5 = ids[:5]
            has_newest = int(any(i in newest_ev_ids for i in top5))
            has_older = any(i in older_ev_ids for i in top5)
            per_q_hits[system]["newest_evidence@5"].append(has_newest)
            per_q_hits[system]["stale_only@5"].append(int(has_older and not has_newest))

        if n % 50 == 0:
            log(
                f"{n} questions: "
                + ", ".join(f"{s} turn@5={np.mean(per_q_hits[s]['turn_recall@5']):.3f}" for s in systems),
                flush=True,
            )

    summary = {
        s: {m: round(float(np.mean(vals)) * 100.0, 2) if vals else 0.0 for m, vals in metrics.items()}
        | {
            "latency_p50_ms": round(float(np.percentile(latencies_ms[s], 50)), 2) if latencies_ms[s] else 0.0,
            "latency_p95_ms": round(float(np.percentile(latencies_ms[s], 95)), 2) if latencies_ms[s] else 0.0,
        }
        for s, metrics in per_q_hits.items()
    }

    # Per-category summary
    by_type: dict[str, dict[str, Any]] = {}
    type_indices: dict[str, list[int]] = defaultdict(list)
    for idx, qt in enumerate(per_q_types):
        type_indices[qt].append(idx)
    for qt, idxs in sorted(type_indices.items()):
        qt_entry: dict[str, Any] = {"n": len(idxs), "systems": {}, "paired_remem_vs": {}}
        for s in systems:
            qt_entry["systems"][s] = {
                m: round(float(np.mean([per_q_hits[s][m][i] for i in idxs])) * 100.0, 2)
                for m in per_q_hits[s]
            }
        if "remem" in systems:
            for other in systems:
                if other == "remem":
                    continue
                qt_entry["paired_remem_vs"][other] = paired_bootstrap_diff(
                    [per_q_hits["remem"]["turn_recall@5"][i] for i in idxs],
                    [per_q_hits[other]["turn_recall@5"][i] for i in idxs],
                )
        by_type[qt] = qt_entry

    # Overall paired comparisons for primary metric turn_recall@5 and session_recall@5
    paired: dict[str, Any] = {}
    if "remem" in systems:
        for other in systems:
            if other == "remem":
                continue
            paired[f"remem_vs_{other}"] = {
                m: paired_bootstrap_diff(per_q_hits["remem"][m], per_q_hits[other][m])
                for m in per_q_hits["remem"]
                if m in ("turn_recall@5", "turn_recall@10", "session_recall@5", "newest_evidence@5")
            }

    return {
        "mode": "retrieval",
        "n_questions": n,
        "systems": list(systems),
        "summary": summary,
        "paired": paired,
        "by_type": by_type,
        "question_ids": per_q_ids,
    }


def evaluate_qa(
    instances: list[dict[str, Any]],
    embedder: Any,
    *,
    llm: CachedLLM,
    judge: CachedLLM,
    include_mem0: bool = False,
    st_model: str = "all-MiniLM-L6-v2",
    base_url: str = "http://localhost:11434/v1",
    pool_k: int = 15,
    top_k: int = 5,
    log: Any = print,
) -> dict[str, Any]:
    """End-to-end LLM QA evaluation comparing plain_search, newest_fact, remem, and optional mem0."""
    systems: list[str] = ["plain_search", "newest_fact", "remem"]
    mem0_client = None
    if include_mem0:
        mem0_client = _build_mem0_client(st_model, base_url, llm.serve_as)
        systems.append("mem0")

    verdicts: dict[str, list[int]] = {s: [] for s in systems}
    per_q_types: list[str] = []
    per_q_ids: list[str] = []
    checker = LLMUpdateChecker(None, llm.model, complete=llm)

    for inst in instances:
        qid = str(inst["question_id"])
        if qid.endswith("_abs"):
            continue
        per_q_ids.append(qid)
        per_q_types.append(str(inst["question_type"]))
        q_time = parse_date(inst["question_date"]) if inst.get("question_date") else time.time()
        q_date = datetime.fromtimestamp(q_time, tz=timezone.utc).strftime("%Y-%m-%d")

        # Build shared top-pool_k user-turn candidate pool (matching run_real_knowledge_update.py)
        turns: list[tuple[str, str, float]] = []
        for si, (sid, date, session) in enumerate(
            zip(inst["haystack_session_ids"], inst["haystack_dates"], inst["haystack_sessions"])
        ):
            ts = parse_date(date)
            if ts > q_time:
                continue
            for j, turn in enumerate(session):
                if turn["role"] != "user":
                    continue
                text = turn["content"].strip()[:4000]
                if len(text) < 8:
                    continue
                turns.append((f"{si}:{sid}::{j}", text, ts))

        if hasattr(embedder, "warm"):
            embedder.warm([t[1] for t in turns] + [inst["question"]])
        q_vec = np.asarray(embedder.embed_one(inst["question"]), dtype=np.float32)
        if turns:
            mat = np.asarray([embedder.embed_one(t[1]) for t in turns], dtype=np.float32)
            sims = mat @ q_vec
            pool_idx = sorted(range(len(turns)), key=lambda i: -float(sims[i]))[:pool_k]
            pool_turns = sorted((turns[i] for i in pool_idx), key=lambda x: x[2])
        else:
            pool_turns = []

        # Extract facts chronologically once (shared by newest_fact and remem)
        extracted: list[tuple[float, str, Any]] = []
        known_keys: list[str] = []
        for _fid, text, ts in pool_turns:
            key_hint = f"\nExisting entity.attribute keys: {', '.join(known_keys[-30:])}\n" if known_keys else ""
            raw = llm(PROMPT + key_hint + f"User: {text}", max_tokens=500)
            for ef in parse_facts(raw):
                extracted.append((ts, text, ef))
                if ef.entity and ef.attribute:
                    k_str = f"{ef.entity}.{ef.attribute}"
                    if k_str not in known_keys:
                        known_keys.append(k_str)

        def _answer_and_judge(ctx_lines: list[str], *, _q_date: str = q_date, _inst: dict[str, Any] = inst) -> int:
            ctx_block = "\n".join(ctx_lines) if ctx_lines else "(no memories)"
            ans = llm(ANSWER_PROMPT.format(date=_q_date, ctx=ctx_block, question=_inst["question"]), max_tokens=200)
            verdict_raw = judge(
                JUDGE_PROMPT.format(question=_inst["question"], answer=_inst["answer"], response=ans),
                max_tokens=10,
            )
            return int(verdict_raw.strip().lower().startswith("yes"))

        # 1. plain_search
        plain_mem = _make_retrieval_memory("plain_search", embedder, top_k)
        for fid, text, ts in pool_turns:
            plain_mem.add(text, when=ts, role="note", fact_id=fid)
        plain_hits = plain_mem.search(inst["question"], k=top_k, now=q_time).items
        verdicts["plain_search"].append(_answer_and_judge([
            f"- [{datetime.fromtimestamp(h.time or 0, tz=timezone.utc).strftime('%Y-%m-%d')}] {h.text}"
            for h in plain_hits
        ]))

        # 2. newest_fact (overwrite older fact on same entity+attribute)
        nf_mem = _make_retrieval_memory("plain_search", embedder, top_k)
        for ts, src, ef in extracted:
            nf_mem.add(ef.text, entity=ef.entity, attribute=ef.attribute, role=ef.role, when=ts,
                       update="replace" if (ef.entity and ef.attribute) else "keep", source=src)
        nf_hits = nf_mem.search(inst["question"], k=top_k, now=q_time).items
        verdicts["newest_fact"].append(_answer_and_judge([
            f"- [{datetime.fromtimestamp(h.time or 0, tz=timezone.utc).strftime('%Y-%m-%d')}] {h.text}"
            for h in nf_hits
        ]))

        # 3. remem (source-checked supersession + source excerpt)
        rm_mem = ReMem(None, embedder=embedder, config=default_config(top_k=top_k),
                       autosave=False, update_checker=checker)
        for ts, src, ef in extracted:
            rm_mem.add(ef.text, entity=ef.entity, attribute=ef.attribute, role=ef.role, when=ts,
                       update="check", source=src)
        rm_hits = rm_mem.search(inst["question"], k=top_k, now=q_time).items
        verdicts["remem"].append(_answer_and_judge([
            f"- [{datetime.fromtimestamp(h.time or 0, tz=timezone.utc).strftime('%Y-%m-%d')}] {h.text}"
            + (f" (source: {h.source[:300]})" if h.source else "")
            for h in rm_hits
        ]))

        # 4. mem0 (if enabled)
        if mem0_client is not None:
            uid = f"lme_{qid}"
            for _fid, text, _ts in pool_turns:
                mem0_client.add(text, user_id=uid)
            m0_res = mem0_client.search(inst["question"], user_id=uid, limit=top_k)
            rows = m0_res.get("results", m0_res) if isinstance(m0_res, dict) else m0_res
            m0_lines = [f"- {r['memory'] if isinstance(r, dict) and 'memory' in r else str(r)}" for r in rows[:top_k]]
            verdicts["mem0"].append(_answer_and_judge(m0_lines))

        if len(per_q_ids) % 20 == 0:
            log(
                f"{len(per_q_ids)} QA questions: "
                + ", ".join(f"{s}={np.mean(verdicts[s]) * 100:.1f}%" for s in systems),
                flush=True,
            )

    summary = {s: {"qa_accuracy": round(float(np.mean(v)) * 100.0, 2) if v else 0.0} for s, v in verdicts.items()}
    paired = {
        f"remem_vs_{other}": paired_bootstrap_diff(verdicts["remem"], verdicts[other])
        for other in systems
        if other != "remem"
    }
    by_type: dict[str, Any] = {}
    type_indices: dict[str, list[int]] = defaultdict(list)
    for idx, qt in enumerate(per_q_types):
        type_indices[qt].append(idx)
    for qt, idxs in sorted(type_indices.items()):
        by_type[qt] = {
            "n": len(idxs),
            "systems": {s: round(float(np.mean([verdicts[s][i] for i in idxs])) * 100.0, 2) for s in systems},
            "paired_remem_vs": {
                other: paired_bootstrap_diff([verdicts["remem"][i] for i in idxs], [verdicts[other][i] for i in idxs])
                for other in systems
                if other != "remem"
            },
        }
    return {
        "mode": "qa",
        "n_questions": len(per_q_ids),
        "systems": systems,
        "summary": summary,
        "paired": paired,
        "by_type": by_type,
        "question_ids": per_q_ids,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Pre-registered scaled LongMemEval evaluation for ReMem's main claim.")
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--mode", choices=["retrieval", "qa"], default="retrieval")
    ap.add_argument("--embedder", choices=["st", "hash"], default="st")
    ap.add_argument("--st-model", default="all-MiniLM-L6-v2")
    ap.add_argument("--limit", type=int, default=None, help="optional cap (default: all 470 non-abstention questions)")
    ap.add_argument("--per-type-limit", type=int, default=None)
    ap.add_argument("--include-mem0", action="store_true")
    ap.add_argument("--model", default="qwen2.5:3b")
    ap.add_argument("--serve-model", default=None)
    ap.add_argument("--judge-model", default="qwen3-coder:30b")
    ap.add_argument("--serve-judge", default=None)
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1"))
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "main_claim_eval")
    a = ap.parse_args()

    instances = [
        item for item in json.loads(a.data.read_text(encoding="utf-8"))
        if not str(item["question_id"]).endswith("_abs")
    ]
    if a.per_type_limit:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in instances:
            groups[str(item["question_type"])].append(item)
        instances = [
            row
            for grp in groups.values()
            for row in sorted(grp, key=lambda r: hashlib.sha256(str(r["question_id"]).encode()).digest())[: a.per_type_limit]
        ]
    if a.limit is not None:
        instances = instances[: a.limit]

    if a.embedder == "st":
        from remem.embedders import SentenceTransformerEmbedder
        embedder: Any = SentenceTransformerEmbedder(a.st_model)
        emb_label = a.st_model
    else:
        from remem.offline import ConceptHashEmbedder
        embedder = ConceptHashEmbedder(256)
        emb_label = "ConceptHashEmbedder(256)"

    a.out.mkdir(parents=True, exist_ok=True)
    if a.mode == "retrieval":
        res = evaluate_retrieval(instances, embedder)
    else:
        from openai import OpenAI
        client = OpenAI(base_url=a.base_url, api_key=os.environ.get("OPENAI_API_KEY", "ollama"))
        llm = CachedLLM(client, a.model, a.out / "llm_cache.jsonl", serve_as=a.serve_model)
        judge = CachedLLM(client, a.judge_model, a.out / "judge_cache.jsonl", serve_as=a.serve_judge)
        res = evaluate_qa(
            instances,
            embedder,
            llm=llm,
            judge=judge,
            include_mem0=a.include_mem0,
            st_model=a.st_model,
            base_url=a.base_url,
        )

    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "data": a.data.name,
        "embedder": emb_label,
        **res,
    }
    out_file = a.out / f"main_claim_{a.mode}.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"n_questions": res["n_questions"], "summary": res["summary"], "paired": res["paired"]}, indent=2))
    print(f"Wrote {out_file}")


if __name__ == "__main__":
    main()
