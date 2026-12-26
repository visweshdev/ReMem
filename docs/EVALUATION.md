# Evaluation, limitations, and failure analysis

This document reports ReMem's full benchmark methodology, public-data results (including negative results), limitations, failure analysis, and future work. For deeper protocol details and per-question traces, see [SUPERSESSION_EVALUATION.md](SUPERSESSION_EVALUATION.md), [FEEDBACK_ABLATION.md](FEEDBACK_ABLATION.md), [WORKFLOW_ASSISTANT.md](WORKFLOW_ASSISTANT.md), and [REPRODUCING.md](REPRODUCING.md).

## Contents

1. [Evaluation methodology](#evaluation-methodology)
2. [Results](#results)
3. [Limitations](#limitations)
4. [Failure analysis](#failure-analysis)
5. [Future work](#future-work)

## Evaluation methodology

The experiments use public benchmarks and local models. LongMemEval and LoCoMo use different history constructions and scoring protocols.

* **Data.** LongMemEval (`longmemeval_s_cleaned.json`, ICLR 2025): ~50 chat sessions of history per question.
* **Knowledge-update QA** (`experiments/run_real_knowledge_update.py`): the 72 non-abstention knowledge-update questions. Per question, the 15 user turns most similar to the question (MiniLM, dated before the question) form a shared candidate pool; this holds every evidence turn for 97% of questions. Each pool turn is turned into facts by a real LLM (qwen2.5:3b) in chronological order, without seeing the question, using `remem/extract.py`'s prompt plus the list of keys already in use (mean 26.4 facts and 7.5 distinct keys per question). Keys are whatever the LLM writes: no hand-written schema. Every system serves 5 memories, shown with their dates; the same LLM answers with the same prompt; a larger local model (qwen3-coder:30b) judges with LongMemEval's knowledge-update rule. The small model was tried as judge and rejected (it marked "25:50" wrong against "25 minutes and 50 seconds (or 25:50)"); 24 judge verdicts were checked by hand and all were right. Judge-free metrics come from provenance: is the newest evidence turn in the context, and is only the outdated one there. Intervals are 95% paired bootstrap over questions. Hypotheses are saved for the official GPT-4o judge (`results/real_knowledge_update/hyp_*.jsonl`).
* **Retrieval** (`experiments/run_longmemeval.py`): all 470 non-abstention questions, every turn stored as one memory, recall of evidence turns.
* The **outcome-feedback ablation** uses LoCoMo, which provides several questions over each of ten generated conversations. All arms share the same warm-up and held-out questions, corpus, candidate pool, answer model, and budgets. Only feedback-on receives warm-up outcomes. Each held-out search uses a frozen copy of its arm's warm-up state. [Full protocol and results](FEEDBACK_ABLATION.md)

## Results

### Real data: LongMemEval knowledge-update with a real LLM

72 questions, qwen2.5:3b extracting and answering, qwen3-coder:30b judging (`results/real_knowledge_update/`).

<p align="center">
  <img src="img/evidence.png" alt="LongMemEval knowledge-update answer accuracy minus plain search: extracted facts -1.4 pp (95% CI -13.9 to +11.1); newest fact per key -18.1 pp (95% CI -31.9 to -4.2); ReMem -18.1 pp (95% CI -31.9 to -4.2)" width="90%">
</p>

| System | Answer accuracy | Newest fact in context | Only the outdated fact in context | Memories served |
|---|---:|---:|---:|---:|
| Plain search over raw chat turns | **63.9%** | 75.0% | 19.4% | 5.0 |
| LLM-extracted facts, similarity only | 62.5% | 80.6% | 13.9% | 5.0 |
| Extracted facts + keep newest fact per key (rule, no learning) | 45.8% | 55.6% | 13.9% | 4.9 |
| Extracted facts + **ReMem** (library defaults, v0.2) | 45.8% | 58.3% | 12.5% | 4.8 |

Paired differences in accuracy:

| Comparison | Difference |
|---|---:|
| extracted facts − plain search | -1.4 pp (95% CI -13.9 to +11.1) |
| newest-per-key rule − extracted facts | -16.7 pp (95% CI -29.2 to -4.2) |
| **ReMem − plain search** | **-18.1 pp (95% CI -31.9 to -4.2)** |
| ReMem − newest-per-key rule | +0.0 pp (95% CI +0.0 to +0.0) |

**ReMem 0.2 is worse than plain search here, and the cause is supersession.** Turning chat into facts costs nothing (within noise). Adding "a newer fact on the same key replaces the older one" costs about 17 points, and ReMem behaves exactly like that rule because it gets no feedback on this data. The newest evidence was in the context for 80.6% of questions with extracted facts, but only 58.3% with ReMem: correct facts were retired. Example: the extractor filed "personal best 5K time 25:50" and the later "hopes to beat their personal best" under the same key `user.personal_best_time`, so the vaguer, later fact replaced the answer. A small extractor uses broad keys, and broad keys make "same key, different words" look like an update. Stale facts were only a small problem to begin with: the answering LLM, shown dates, mostly picks the newest value by itself (only-outdated-in-context drops from 13.9% to 12.5%, which buys little).

A larger extractor with more consistent keys may change this; that has not been tested.

### Real data: LongMemEval retrieval (no LLM)

470 questions, MiniLM embeddings, every turn one memory. *turn@k*: an evidence turn is among the k retrieved; *session@k*: a retrieved turn comes from an evidence session. Recency measured from each question's date (`results/longmemeval/retrieval.json`):

| System | turn@5 | turn@10 | session@5 | session@10 |
|---|---:|---:|---:|---:|
| similarity only | 70.4 | 82.3 | 91.1 | 93.2 |
| static score (similarity + recency) | 71.7 | 82.8 | 91.1 | 93.4 |
| ReMem | 71.7 | 82.8 | 91.1 | 93.4 |

ReMem ties the recency baseline: with no feedback and no entity/attribute keys on raw turns, only recency is active. (69 questions have haystack sessions dated after the question; every system, as designed, does not serve them, so absolute numbers are lower than in a run that ignores dates: 74.7 turn@5 for all three systems, `results/longmemeval_clocknow/retrieval.json`.)

### LoCoMo outcome-feedback ablation

80 held-out questions across ten conversations with Qwen2.5 3B, the same five-turn cap, and the same token budgets.

| System | Exact-match accuracy | Reference-equivalent accuracy | Evidence hit | Evidence recall |
| --- | ---: | ---: | ---: | ---: |
| Plain search | 7.50% | **15.00%** | **37.50%** | **28.99%** |
| ReMem, feedback off | 6.25% | 12.50% | 31.25% | 24.63% |
| ReMem, feedback on | 7.50% | 13.75% | 32.50% | 25.88% |

Feedback changed some rankings. Its single answer gain matched a reference with an apparent speaker attribution error. Both ReMem settings tied on answer accuracy after excluding that item. [Protocol, paired results, and failure analysis](FEEDBACK_ABLATION.md)

### Source-checked supersession and workflow follow-ups

- **470-question LongMemEval retrieval study (`all-MiniLM-L6-v2`):** ReMem achieved **72.55%** `turn_recall@5` vs **70.64%** for `plain_search` (**+1.91 pp**, 95% CI **+0.43 to +3.40**, exact McNemar $p = 0.0225$) and **34.68%** for recency-first `newest_fact` (**+37.87 pp**); `newest_evidence@5` rose from **53.19%** to **55.74%** (**+2.55 pp**, 12–0 wins, $p = 0.0005$) with zero per-category regressions. Full end-to-end 470-question LLM QA + Mem0 comparison is scripted under the documented protocol and still pending. [Protocol](MAIN_CLAIM_PROTOCOL.md) · [Results](MAIN_CLAIM_RESULTS.md)
- The 72-question rerun found **69.4%** answer accuracy for source-checked ReMem, **62.5%** for raw cosine, **63.9%** for extracted-fact cosine, and **45.8%** for newest-per-key. The gain over newest-per-key was **23.6 pp** (95% interval **+11.1 to +36.1 pp**). The gain over raw cosine was **6.9 pp** (95% interval **−5.6 to +18.1 pp**). The report includes the two 36-question splits and the earlier text-only checker on the development split. [Supersession evaluation](SUPERSESSION_EVALUATION.md)
- FactConsolidation defines implicit updates through record order. On that external slice, newest-per-key matched the top value on 80% of questions and the guarded checker on 29%. [External transfer diagnostic](SUPERSESSION_EVALUATION.md#external-transfer-check)
- With a side-effect-free replay callback, feedback can measure which retrieved memories affect an action. The support-routing experiment reports held-out success, credit assigned to distractors, retrieval time, context tokens, and storage. [Support-routing example](WORKFLOW_ASSISTANT.md)
- Build and clean-install the versioned distribution before reproducing results. [Release and independent review guide](REPRODUCING.md)

## Limitations

* **The comparison with plain search remains uncertain.** The original LongMemEval knowledge-update run favored plain search by 18.1 pp. The source-checked follow-up scored higher than the rerun cosine baseline, with a paired interval spanning zero. [Supersession results](SUPERSESSION_EVALUATION.md#longmemeval-results)
* **Supersession on LLM-extracted keys is risky.** In ReMem 0.2, key matching with a 3B extractor retired correct facts more often than it removed harmful stale ones. The current API requires either a declared replacement or a checker confirmation.
* **Feedback evidence comes from controlled tasks.** LoCoMo uses reference-graded answers, and the support-routing workflow uses a simulated dispatcher. Deployment outcomes and the MCP server's inferred feedback remain open questions.
* **Knowledge-update QA uses small extraction and answer models.** It uses Qwen2.5 3B and a local Qwen3-Coder 30B judge for 72 questions. Extraction runs on each question's 15-turn candidate pool. Temporal reasoning and multi-session results measure retrieval.
* **Credit signals have limits.** Citations are self-reported, value use is lexical, and leave-one-out requires a replayable task.

## Failure analysis

In the original 0.2 run, ReMem lost the newest evidence on 10 of the 18 questions that extracted-fact similarity answered correctly and ReMem missed. Newest-per-key removed that evidence at a similar rate while retaining the same similarity ranking. The archived traces include each system's context, answer, and judge verdict. [Original per-question traces](../results/real_knowledge_update/v0.2_all72/per_question.jsonl)

The rerun traces show when source checking preserved a correct measurement and when the answer model still chose the wrong time frame. [Supersession cases](SUPERSESSION_EVALUATION.md#representative-cases)

The LoCoMo analysis traces how prior credit changed evidence rank and how distractors, candidate misses, and a suspect reference affected answers. [Representative cases](FEEDBACK_ABLATION.md#representative-cases)

## Future work

Re-run knowledge-update QA with a larger extractor and the official judge. Compare source-checked replacement with a matched no-retirement arm on fresh questions. Test feedback with observed deployment outcomes and expand end-to-end QA to temporal and multi-session questions.
