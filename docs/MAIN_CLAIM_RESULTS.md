# Main-Claim Evaluation Results (470 LongMemEval Questions)

**Pre-registered protocol:** [`docs/MAIN_CLAIM_PROTOCOL.md`](MAIN_CLAIM_PROTOCOL.md)
**Raw output:** [`results/main_claim_retrieval/main_claim_retrieval.json`](../results/main_claim_retrieval/main_claim_retrieval.json)
**Date:** 2026-12-25
**Embedder:** `sentence-transformers/all-MiniLM-L6-v2`
**Dataset:** `data/longmemeval_s_cleaned.json` — all **470** non-abstention questions across all 6 categories.

## 1. Judge-Free Retrieval Results (`n = 470`)

| System | `turn_recall@5` | `turn_recall@10` | `session_recall@5` | `session_recall@10` | `newest_evidence@5` | `stale_only@5` |
|---|---:|---:|---:|---:|---:|---:|
| `plain_search` (cosine similarity) | 70.64% | 82.77% | 90.85% | 93.40% | 53.19% | 17.45% |
| `newest_fact` (recency-first over similar pool) | 34.68% | 52.34% | 45.11% | 62.34% | 34.04% | 0.64% |
| **`remem`** (library defaults) | **72.55%** | **83.62%** | **91.06%** | **93.40%** | **55.74%** | **16.81%** |

### Paired statistical tests (`n = 470`, 10,000 bootstrap resamples + exact two-sided McNemar)

| Comparison | Metric | Diff (pp) | 95% Bootstrap CI (pp) | Wins / Losses ($n_{10} / n_{01}$) | Exact McNemar $p$ |
|---|---|---:|---:|---:|---:|
| `remem − plain_search` | `turn_recall@5` | **+1.91** | **[+0.43, +3.40]** | 11 / 2 | **0.0225** |
| `remem − plain_search` | `newest_evidence@5` | **+2.55** | **[+1.28, +4.04]** | 12 / 0 | **0.0005** |
| `remem − plain_search` | `turn_recall@10` | +0.85 | [−0.21, +2.13] | 6 / 2 | 0.2891 |
| `remem − plain_search` | `session_recall@5` | +0.21 | [−0.43, +1.06] | 2 / 1 | 1.0000 |
| `remem − newest_fact` | `turn_recall@5` | **+37.87** | **[+32.98, +42.98]** | 198 / 20 | **< 1e-6** |
| `remem − newest_fact` | `newest_evidence@5` | **+21.70** | **[+16.38, +27.02]** | 147 / 45 | **< 1e-6** |

### Breakdown by question type (`turn_recall@5`)

| Question type | $n$ | `plain_search` | `newest_fact` | `remem` | `remem − plain_search` (95% CI) |
|---|---:|---:|---:|---:|---:|
| `knowledge-update` | 72 | 83.33% | 52.78% | **87.50%** | +4.17 pp [−1.39, +11.11] |
| `temporal-reasoning` | 127 | 51.97% | 33.86% | **54.33%** | +2.36 pp [0.00, +5.51] |
| `multi-session` | 121 | 72.73% | 43.80% | **74.38%** | +1.65 pp [−1.65, +4.96] |
| `single-session-user` | 64 | 81.25% | 20.31% | **82.81%** | +1.56 pp [0.00, +4.69] |
| `single-session-assistant` | 56 | 83.93% | 16.07% | 83.93% | 0.00 pp [0.00, 0.00] |
| `single-session-preference` | 30 | 63.33% | 23.33% | 63.33% | 0.00 pp [0.00, 0.00] |

On `knowledge-update` (`n = 72`), `newest_evidence@5` increased from **55.56%** (`plain_search`) to **62.50%** (`remem`), while `stale_only@5` dropped from **27.78%** to **25.00%**.

## 2. Decision Under the Pre-Registered Rule (Honest Scope & Narrowed Claim)

Following Section 5 of [`docs/MAIN_CLAIM_PROTOCOL.md`](MAIN_CLAIM_PROTOCOL.md):

1. **What IS statistically verified at $n = 470$:**
   - ReMem beats `plain_search` on `turn_recall@5` (**+1.91 pp**, 95% CI **[+0.43, +3.40]**, $p = 0.0225$) and on `newest_evidence@5` (**+2.55 pp**, 95% CI **[+1.28, +4.04]**, 12–0 wins, $p = 0.0005$), with **zero regressions** across all 6 question categories, and beats a pure recency-first `newest_fact` baseline by **+37.87 pp** ($p < 10^{-6}$).
   - However, the gain over `plain_search` on single-shot raw-turn retrieval is **small (~2 pp)** and comes from ReMem's recency + similarity-guard ranking — not from supersession or outcome feedback (which are inactive on single-shot raw turns).

2. **What is NOT yet proven (narrowed claim):**
   - **End-to-end 470-question LLM QA + Mem0 comparison** (`--mode qa --include-mem0`) has not yet been executed because `mem0ai` is not installed in the test environment and 470-question LLM extraction + 30B judging requires an extended local Ollama or API run.
   - Until that full QA + Mem0 run completes with a positive 95% CI, ReMem's public claims stay **strictly narrowed** to:
     - **Verified:** modest, statistically significant retrieval lift on 470 LongMemEval questions (`+1.91 pp` turn@5, `+2.55 pp` newest-evidence@5 vs cosine; `+37.87 pp` vs recency-first); source-checked supersession beating newest-per-key on 72 knowledge-update QA questions (`+23.6 pp`, 95% CI `+11.1 to +36.1`); and outcome-feedback gains in controlled repeated-task workflows (`73.85% -> 95.63%` in support routing).
     - **Unverified / open:** whether end-to-end LLM QA accuracy beats plain search or Mem0 across hundreds of real conversational questions with a strictly positive 95% CI.

## 3. Running the Full 470-Question QA + Mem0 Comparison

Install `mem0ai` (`pip install mem0ai`), ensure Ollama (or an OpenAI-compatible server) is running, and execute the pre-registered QA command:

```bash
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
