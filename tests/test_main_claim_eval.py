"""Unit tests for the pre-registered main-claim evaluation harness."""

from __future__ import annotations

import pytest

from experiments.run_main_claim_eval import (
    evaluate_retrieval,
    exact_mcnemar_pvalue,
    paired_bootstrap_diff,
)


def test_exact_mcnemar_and_paired_bootstrap():
    # Equal arrays -> diff 0, p=1.0
    res = paired_bootstrap_diff([1, 0, 1, 0], [1, 0, 1, 0], n_resamples=500, seed=1)
    assert res["diff_pp"] == 0.0 and res["mcnemar_p"] == 1.0 and res["n10"] == 0 and res["n01"] == 0

    # Clear win: 20 wins, 0 losses -> p = 2 * 2^-20 < 1e-5
    p = exact_mcnemar_pvalue(20, 0)
    assert p < 1e-5
    a = [1] * 25 + [0] * 5
    b = [1] * 5 + [0] * 25
    win = paired_bootstrap_diff(a, b, n_resamples=2000, seed=7)
    assert win["diff_pp"] == pytest.approx(66.67, abs=0.1)
    assert win["ci_low_pp"] > 0.0 and win["mcnemar_p"] < 1e-5


def test_evaluate_retrieval_compares_plain_newest_and_remem(embedder):
    instances = [
        {
            "question_id": "q1",
            "question_type": "knowledge-update",
            "question": "Where is billing hosted?",
            "question_date": "2023/06/10 (Sat) 12:00",
            "answer_session_ids": ["s2"],
            "haystack_session_ids": ["s1", "s2"],
            "haystack_dates": ["2023/05/01 (Mon) 10:00", "2023/06/01 (Thu) 10:00"],
            "haystack_sessions": [
                [{"role": "user", "content": "Our billing service is hosted in region us-east-1.", "has_answer": False}],
                [{"role": "user", "content": "Our billing service moved to region eu-west-1.", "has_answer": True}],
            ],
        },
        {
            "question_id": "q_abs",
            "question_type": "knowledge-update",
            "question": "Ignored abstention",
            "question_date": "2023/06/10 (Sat) 12:00",
            "answer_session_ids": [],
            "haystack_session_ids": [],
            "haystack_dates": [],
            "haystack_sessions": [],
        },
    ]
    res = evaluate_retrieval(instances, embedder, ks=(5,), log=lambda *a, **kw: None)
    assert res["n_questions"] == 1
    assert set(res["systems"]) == {"plain_search", "newest_fact", "remem"}
    assert "remem_vs_plain_search" in res["paired"]
    assert "remem_vs_newest_fact" in res["paired"]
    assert res["summary"]["remem"]["turn_recall@5"] == 100.0
