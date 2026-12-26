# Evaluation Protocol: Testing ReMem's Main Claim

**Status:** Documented evaluation protocol (committed alongside the 470-question retrieval results in [`docs/MAIN_CLAIM_RESULTS.md`](MAIN_CLAIM_RESULTS.md); end-to-end QA + Mem0 run pending).
**Date:** 2026-12-25
**Script:** [`experiments/run_main_claim_eval.py`](../experiments/run_main_claim_eval.py)

## 1. Motivation & Why 72 Questions Are Not Enough

In the earlier LongMemEval knowledge-update rerun (`n = 72`), source-checked ReMem scored **69.4%** vs **62.5%** for plain cosine search (`+6.9 pp`). The paired 95% bootstrap confidence interval was **−5.6 to +18.1 pp**, which spans zero.

With paired discordance rate $p_d \approx 0.25$:
- At $n = 72$, the 95% CI half-width is $\approx \pm 11.8$ pp — unable to distinguish a real $+6$ pp gain from zero.
- At **$n = 470$** (all non-abstention questions in `longmemeval_s_cleaned.json`), the 95% CI half-width shrinks to $\approx \pm 3.9$ pp, providing >80% power (two-sided $\alpha = 0.05$) to detect a $\ge 5$ pp paired gain.

## 2. Dataset & Question Coverage

**Benchmark:** `data/longmemeval_s_cleaned.json` (LongMemEval-S, ICLR 2025) — **all 470 non-abstention questions** (`question_id` not ending in `_abs`), spanning all 6 categories:

| Question type | Count |
|---|---:|
| `temporal-reasoning` | 127 |
| `multi-session` | 121 |
| `knowledge-update` | 72 |
| `single-session-user` | 64 |
| `single-session-assistant` | 56 |
| `single-session-preference` | 30 |
| **Total** | **470** |

No questions are dropped post-hoc. Both overall metrics (all 470) and per-category breakdowns (all 6 types) are reported.

## 3. Systems Compared

All arms share the exact same embedder (`sentence-transformers` `all-MiniLM-L6-v2`), identical per-question history cutoff (`turn_date <= question_date`), identical `k = 5` retrieval cap, identical answer prompt/model, and identical judge prompt/model.

1. **`plain_search`** — Pure cosine similarity over raw conversation turns (no extraction, no recency weighting, no retirement).
2. **`newest_fact`** — Recency / overwrite baseline:
   - *Retrieval mode (judge-free):* similarity-filtered candidates ranked newest-first (recency-dominant baseline).
   - *End-to-end QA mode:* LLM-extracted facts with key-overwrite replacement (newest fact per `(entity, attribute)` retires older facts on the same key).
3. **`remem`** — ReMem library defaults (`default_config(top_k=5)`):
   - *Retrieval mode:* heuristic utility (similarity + recency + similarity guard).
   - *End-to-end QA mode:* LLM-extracted facts + source-checked supersession (`LLMUpdateChecker.check_with_sources`) with original source excerpts shown alongside facts.
4. **`mem0`** — Established external baseline ([`mem0ai`](https://github.com/mem0ai/mem0)) configured via `mem0.Memory.from_config(...)` using the exact same local embedder and LLM backend, retrieving `limit = 5` memories per question.

## 4. Primary & Secondary Success Measures

### Primary metrics
- **End-to-end QA accuracy** (`--mode qa`): judged using LongMemEval's official binary correctness rule (`yes`/`no`).
- **Retrieval `turn_recall@5`** (`--mode retrieval`, judge-free): fraction of questions where at least one ground-truth evidence turn (`has_answer=true`) appears in the top 5 served memories.

### Secondary metrics
- `turn_recall@10`, `session_recall@5`, `session_recall@10`
- For `knowledge-update` questions: `newest_evidence_in_context@5` and `stale_only_in_context@5`
- Per-category breakdown across all 6 question types
- Mean served tokens and retrieval latency (p50 / p95 ms)

### Statistical tests
For every pair of systems $(A, B)$:
- **Paired difference** $\Delta = \text{score}(A) - \text{score}(B)$ in percentage points
- **95% paired bootstrap confidence interval** (10,000 resamples, fixed seed `20261225`)
- **Exact two-sided McNemar $p$-value** on discordant pairs $(n_{10}, n_{01})$

## 5. Decision Rule (Publish Either Way)

Results are published in [`docs/MAIN_CLAIM_RESULTS.md`](MAIN_CLAIM_RESULTS.md) regardless of outcome:

1. **Broad claim confirmed:** ReMem outperforms `plain_search` AND `newest_fact` across all 470 questions with 95% paired CI strictly $> 0$ (lower bound $> 0$ pp, McNemar $p < 0.05$), AND matches or exceeds `mem0` without losing statistical significance.
2. **Narrowed claim (null or category-specific gain):** If the 470-question 95% CI against `plain_search` or `mem0` includes $0$ or is negative, **publish the null/negative result prominently** and narrow ReMem's claims in `README.md` and `docs/EVALUATION.md` strictly to the specific regimes where a statistically verified gain holds (e.g., category-specific gains, declared/source-verified state updates, or multi-turn repeated-task outcome feedback).

## 6. Exact Commands

```bash
# 1. Judge-free 470-question retrieval evaluation (no LLM required; uses local MiniLM)
python experiments/run_main_claim_eval.py \
  --data data/longmemeval_s_cleaned.json \
  --mode retrieval \
  --embedder st \
  --out results/main_claim_retrieval

# 2. Full 470-question end-to-end QA evaluation (requires local Ollama or OpenAI-compatible API; add --include-mem0 with mem0ai)
python experiments/run_main_claim_eval.py \
  --data data/longmemeval_s_cleaned.json \
  --mode qa \
  --embedder st \
  --model qwen2.5:3b \
  --serve-model qwen2.5-3b-4k \
  --judge-model qwen3-coder:30b \
  --serve-judge qwen3-coder-30b-4k \
  --include-mem0 \
  --out results/main_claim_qa
```
