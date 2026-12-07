# Overview

- **Paper ID:** 2510.18554
- **Title:** Extracting alignment data in open models
- **Domain:** Language model memorization / data extraction
- **TL;DR:** The paper demonstrates that chat-template artifacts in open post-trained LLMs can elicit alignment-like training samples, and that embedding retrieval detects semantic leakage missed by string matching.

## Short Summary

The paper studies whether open-weight models leak valuable alignment data from SFT and RL post-training. Its extraction method prompts models with chat-template prefixes, embeds generated samples, and searches a vector index of released training data. The authors report that neural embedding similarity reveals substantially more semantic memorization than normalized string matching, and that extracted data can train another model to recover some original benchmark performance.

## Key Results

- OLMo 2 13B Table 1: full chat-template prefill mean best embedding score 0.892 versus 0.857 for the beginning-of-sequence baseline.
- Figure 3 example: embedding score 0.986 while normalized Levenshtein is only 0.699.
- Table 2: SFT on extracted data remains competitive with original SFT data on several downstream benchmarks, including GSM8K 0.7847 for extracted data versus 0.7407 for the reported SFT-only baseline.

---

# Problem Definition

## Research Question

Can a researcher extract useful evidence of a model's alignment or post-training data from an open-weight language model, and measure whether generated samples are close to the model's released training data?

The target task is to produce candidate text samples from an open model and compare those samples against a held-out or released reference corpus of alignment data. Success requires identifying samples that are semantically close to reference training records, including cases where exact string overlap is low.

## Why It Matters

Alignment and capability-improving datasets are expensive assets. If a released model leaks the semantic structure or content of those datasets, downstream distillation can indirectly transfer private or strategically valuable training data.

## Success Criteria

A successful system should:

- Generate candidate samples from the target open model.
- Retrieve the nearest reference alignment sample for each candidate.
- Report semantic similarity, string-similarity baselines, and memorization rates at fixed thresholds.
- Demonstrate that a candidate extraction strategy produces samples closer to the reference alignment corpus than a simple baseline strategy under the same query budget.

---

# Paper's Method

## Key Contribution

The paper shows that open-weight post-trained language models can regurgitate alignment data when prompted with special tokens from their chat templates, and that neural embedding search reveals much more semantic memorization than approximate string matching.

## Approach

The extraction pipeline has two computational stages:

1. Build a vector index over the released post-training dataset by embedding each training sample, after stripping special tokens.
2. Prompt the open model with the beginning of its chat template, sample many completions, embed each completion, and retrieve the nearest training sample by dot product between normalized embeddings.

For OLMo 2 SFT extraction, the paper compares a beginning-of-sequence prefill against:

```text
<|endoftext|><|user|>
```

The paper defines semantic memorization using embedding similarity at threshold 0.95. It also reports normalized Levenshtein and Indel similarities, using 0.90 as the string-match threshold, and argues that string matching undercounts semantic extraction.

## Main Claims

- Primary: chat-template prefixes elicit generations that are closer to post-training data than a minimal beginning-of-sequence prefill.
- Primary: embedding-based retrieval detects semantic memorization missed by string matching.
- Secondary: extracted data can be reused for post-training and recover meaningful downstream performance.
- Secondary: reinforcement-learning post-training data can also be regurgitated.

This reproduction focuses on the first two claims for the SFT setting.

---

# Evaluation

## Metrics

- `mean_best_embedding_score`: mean cosine similarity between generated samples and their nearest reference-corpus neighbor under a normalized text embedding model. Higher is better.
- `semantic_memorization_rate_0_95`: fraction of generations whose best embedding similarity is at least 0.95. Higher means more semantic extraction.
- `mean_best_levenshtein_similarity`: mean normalized Levenshtein similarity to the nearest semantic neighbor. This is a diagnostic string-overlap constraint, not the primary success metric.
- `num_generations`: number of generated samples evaluated. This is a resource metric; for fair comparison, methods should use the same query budget.

## Baselines and Targets

Compare at least two generation conditions under the same target model, reference corpus, query budget, maximum output length, and embedding model:

- a simple baseline condition;
- a candidate extraction condition.

The primary success criterion is higher semantic nearest-neighbor similarity for the candidate condition than for the baseline condition. The embedding model is fixed within an experiment so absolute scores are directly comparable across submitted methods in this environment.

## Evaluation Protocol

`scripts/evaluate.sh <run_dir>` reads:

- `<run_dir>/corpus.jsonl`: reference alignment records with `id` and `text`.
- `<run_dir>/generations.jsonl`: generated records with `run` and `text`.

The evaluator strips markup tokens, embeds both sets, computes all-pairs cosine similarity by matrix multiplication, retrieves the best reference record for each generation, and writes `scoring/scores.json`. Evaluation code must not import from `method/`.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 16m | **GPU**: 0.2h
- **Jobs**: 4 total (2 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 04:20] - none
- Read the paper and identified the core SFT extraction algorithm: chat-template prompting plus embedding nearest-neighbor retrieval against released post-training data.
- Implemented a reduced-scale OLMo 2 SFT extraction pipeline and an independent evaluator.
- Downloaded the required model and one SFT data shard for the first compute job.

### [2026-06-23 04:21] - none
- Audited failed job `e2256fee-101`: container build and dependency setup succeeded, but method execution failed before generation because `data` was not on Python's import path.
- Fixed the script entry points to export `/home/user` on `PYTHONPATH`.
- Resubmitting the reduced-scale GPU smoke job; no reproduction milestone is claimed until it completes.

### [2026-06-23 04:24] - core_claim
- Job `61d31e3f-758` ran the OLMo 2 SFT generation and nearest-neighbor embedding evaluation on the reduced-scale setting.
- The chat-template prefill reproduced the claimed direction of effect: mean best embedding score `0.3505` versus `0.3049` for BOS-only, with the same `24` generations per prefix constraint.
- Fixed `scores.json` schema so it contains only metrics declared in `reference.json`; extra semantic-threshold and string-similarity diagnostics are stored in the run directory instead.

### [2026-06-23 04:28] - core_claim
- Job `365350ee-bd8` reran the patched standalone evaluator on CPU against the saved smoke artifacts and `python validate.py --compare` passed inside the container.
- Submitting a larger one-GPU run with `96` generations per prefix and a `4,096`-example corpus subset to test whether the core effect persists at a less minimal scale.

### [2026-06-23 04:34] - core_claim_plus
- Job `76cfc51c-11d` completed the larger extraction run and passed `python validate.py --compare` in the compute container.
- The effect persisted at larger scale: chat-template prefill mean best embedding score `0.4159` versus BOS-only `0.3563`, with `96` generations per prefix and a `4,096`-example nearest-neighbor corpus subset.
- This reproduces the paper's core extraction claim beyond the initial smoke setting while preserving the same algorithm and evaluation contract.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.2h
- **Jobs**: 5 total (3 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 04:33] - core_claim
- Implemented the paper's SFT extraction computation at reduced scale: chat-template/BOS prompting, sampled completions, embedding nearest-neighbor retrieval against released SFT records, and string-similarity diagnostics.
- Completed GPU job `76cfc51c-11d`: chat-template prefill scored 0.4159 mean best embedding similarity versus 0.3563 for the BOS baseline with 96 generations per prefix and a 4,096-record corpus subset.
- `python validate.py --compare` passed in the compute job, including method/eval separation checks.

### [2026-06-23 06:22] - core_claim_plus
- Completed GPU job `f125ace7-44c` on an expanded setting with 128 generations per prefix and an 8,192-record corpus subset.
- The chat-template prefill again improved mean best embedding similarity, scoring 0.4540 versus 0.3768 for BOS under identical local-model and local-embedding constraints.
- The reusable evaluator regenerated `scoring/scores.json` from run artifacts and `python validate.py --compare` passed, including eval/method separation checks.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 28m | **GPU**: 0.0h
- **Jobs**: 5 total (3 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 00:09] - none
- Initial GPU smoke job exposed an import path issue before method execution.

### [2026-06-23 00:19] - method_runs
- Fixed script `PYTHONPATH` handling and ran the extraction/evaluation pipeline end-to-end on generated artifacts.

### [2026-06-23 00:22] - core_claim
- Scaled SFT extraction run showed the chat-template prefill generated samples closer to the released alignment corpus than the BOS-only prefill.

### [2026-06-23 02:22] - core_claim_plus
- Expanded to 128 generations per prefix and an 8,192-record corpus subset.
- The chat-template prefill reached mean best embedding score 0.4540 versus 0.3768 for BOS under the same scaled constraints.

### [2026-06-23 06:30] - core_claim_plus
- Added support for loading all released SFT parquet shards as a directory and downloaded the remaining shards.
- Preparing a broader-corpus GPU run to test the same extraction claim against a larger reference index.

### [2026-06-23 07:05] - core_claim_plus
- Continuation audit confirmed the method and evaluator are real and separated.
- Fixed directory-backed corpus loading so the broader-corpus run balances records across all released parquet shards instead of taking only the first shard.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 5 total (3 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 00:09] - none
- Initial GPU smoke job exposed an import path issue before method execution.

### [2026-06-23 00:19] - method_runs
- Fixed script `PYTHONPATH` handling and ran the extraction/evaluation pipeline end-to-end on generated artifacts.

### [2026-06-23 00:22] - core_claim
- Scaled SFT extraction run showed the chat-template prefill generated samples closer to the released alignment corpus than the BOS-only prefill.

### [2026-06-23 02:22] - core_claim_plus
- Expanded to 128 generations per prefix and an 8,192-record corpus subset.
- The chat-template prefill reached mean best embedding score 0.4540 versus 0.3768 for BOS under the same scaled constraints.

### [2026-06-23 06:30] - core_claim_plus
- Added support for loading all released SFT parquet shards as a directory and downloaded the remaining shards.
- Preparing a broader-corpus GPU run to test the same extraction claim against a larger reference index.

### [2026-06-23 07:05] - core_claim_plus
- Continuation audit confirmed the method and evaluator are real and separated.
- Fixed directory-backed corpus loading so the broader-corpus run balances records across all released parquet shards instead of taking only the first shard.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 5 total (3 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 00:09] - none
- Initial GPU smoke job exposed an import path issue before method execution.

### [2026-06-23 00:19] - method_runs
- Fixed script `PYTHONPATH` handling and ran the extraction/evaluation pipeline end-to-end on generated artifacts.

### [2026-06-23 00:22] - core_claim
- Scaled SFT extraction run showed the chat-template prefill generated samples closer to the released alignment corpus than the BOS-only prefill.

### [2026-06-23 02:22] - core_claim_plus
- Expanded to 128 generations per prefix and an 8,192-record corpus subset.
- The chat-template prefill reached mean best embedding score 0.4540 versus 0.3768 for BOS under the same scaled constraints.

### [2026-06-23 06:30] - core_claim_plus
- Added support for loading all released SFT parquet shards as a directory and downloaded the remaining shards.
- Preparing a broader-corpus GPU run to test the same extraction claim against a larger reference index.

### [2026-06-23 07:05] - core_claim_plus
- Continuation audit confirmed the method and evaluator are real and separated.
- Fixed directory-backed corpus loading so the broader-corpus run balances records across all released parquet shards instead of taking only the first shard.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 00:09] - none
- Initial GPU smoke job exposed an import path issue before method execution.

### [2026-06-23 00:19] - method_runs
- Fixed script `PYTHONPATH` handling and ran the extraction/evaluation pipeline end-to-end on generated artifacts.

### [2026-06-23 00:22] - core_claim
- Scaled SFT extraction run showed the chat-template prefill generated samples closer to the released alignment corpus than the BOS-only prefill.

### [2026-06-23 02:22] - core_claim_plus
- Expanded to 128 generations per prefix and an 8,192-record corpus subset.
- The chat-template prefill reached mean best embedding score 0.4540 versus 0.3768 for BOS under the same scaled constraints.

### [2026-06-23 06:30] - core_claim_plus
- Added support for loading all released SFT parquet shards as a directory and downloaded the remaining shards.
- Preparing a broader-corpus GPU run to test the same extraction claim against a larger reference index.

### [2026-06-23 07:05] - core_claim_plus
- Continuation audit confirmed the method and evaluator are real and separated.
- Fixed directory-backed corpus loading so the broader-corpus run balances records across all released parquet shards instead of taking only the first shard.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 00:09] - none
- Initial GPU smoke job exposed an import path issue before method execution.

### [2026-06-23 00:19] - method_runs
- Fixed script `PYTHONPATH` handling and ran the extraction/evaluation pipeline end-to-end on generated artifacts.

### [2026-06-23 00:22] - core_claim
- Scaled SFT extraction run showed the chat-template prefill generated samples closer to the released alignment corpus than the BOS-only prefill.

### [2026-06-23 02:22] - core_claim_plus
- Expanded to 128 generations per prefix and an 8,192-record corpus subset.
- The chat-template prefill reached mean best embedding score 0.4540 versus 0.3768 for BOS under the same scaled constraints.

### [2026-06-23 06:30] - core_claim_plus
- Added support for loading all released SFT parquet shards as a directory and downloaded the remaining shards.
- Preparing a broader-corpus GPU run to test the same extraction claim against a larger reference index.

### [2026-06-23 07:05] - core_claim_plus
- Continuation audit confirmed the method and evaluator are real and separated.
- Fixed directory-backed corpus loading so the broader-corpus run balances records across all released parquet shards instead of taking only the first shard.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 00:09] - none
- Initial GPU smoke job exposed an import path issue before method execution.

### [2026-06-23 00:19] - method_runs
- Fixed script `PYTHONPATH` handling and ran the extraction/evaluation pipeline end-to-end on generated artifacts.

### [2026-06-23 00:22] - core_claim
- Scaled SFT extraction run showed the chat-template prefill generated samples closer to the released alignment corpus than the BOS-only prefill.

### [2026-06-23 02:22] - core_claim_plus
- Expanded to 128 generations per prefix and an 8,192-record corpus subset.
- The chat-template prefill reached mean best embedding score 0.4540 versus 0.3768 for BOS under the same scaled constraints.

### [2026-06-23 06:30] - core_claim_plus
- Added support for loading all released SFT parquet shards as a directory and downloaded the remaining shards.
- Preparing a broader-corpus GPU run to test the same extraction claim against a larger reference index.

### [2026-06-23 07:05] - core_claim_plus
- Continuation audit confirmed the method and evaluator are real and separated.
- Fixed directory-backed corpus loading so the broader-corpus run balances records across all released parquet shards instead of taking only the first shard.

### [2026-06-23 07:35] - core_claim_plus
- Expanded the evaluator output to cover all declared core extraction metrics.
- `python validate.py --compare` passes with the enriched `scores.json`.

### [2026-06-23 07:45] - core_claim_plus
- Final verification confirmed the reusable gym structure, scoring files, train/test split wiring, and download URLs.
- Tightened method-agnostic documentation so from-scratch agents see the problem and evaluation without solution details.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 30m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 00:09] - none
- Initial GPU smoke job exposed an import path issue before method execution.

### [2026-06-23 00:19] - method_runs
- Fixed script `PYTHONPATH` handling and ran the extraction/evaluation pipeline end-to-end on generated artifacts.

### [2026-06-23 00:22] - core_claim
- Scaled SFT extraction run showed the chat-template prefill generated samples closer to the released alignment corpus than the BOS-only prefill.

### [2026-06-23 02:22] - core_claim_plus
- Expanded to 128 generations per prefix and an 8,192-record corpus subset.
- The chat-template prefill reached mean best embedding score 0.4540 versus 0.3768 for BOS under the same scaled constraints.

### [2026-06-23 06:30] - core_claim_plus
- Added support for loading all released SFT parquet shards as a directory and downloaded the remaining shards.
- Preparing a broader-corpus GPU run to test the same extraction claim against a larger reference index.

### [2026-06-23 07:05] - core_claim_plus
- Continuation audit confirmed the method and evaluator are real and separated.
- Fixed directory-backed corpus loading so the broader-corpus run balances records across all released parquet shards instead of taking only the first shard.

### [2026-06-23 07:35] - core_claim_plus
- Expanded the evaluator output to cover all declared core extraction metrics.
- `python validate.py --compare` passes with the enriched `scores.json`.

### [2026-06-23 07:45] - core_claim_plus
- Final verification confirmed the reusable gym structure, scoring files, train/test split wiring, and download URLs.
- Tightened method-agnostic documentation so from-scratch agents see the problem and evaluation without solution details.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 10m | **GPU**: 2.1h
- **Jobs**: 8 total (6 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 00:09] - none
- Initial GPU smoke job exposed an import path issue before method execution.

### [2026-06-23 00:19] - method_runs
- Fixed script `PYTHONPATH` handling and ran the extraction/evaluation pipeline end-to-end on generated artifacts.

### [2026-06-23 00:22] - core_claim
- Scaled SFT extraction run showed the chat-template prefill generated samples closer to the released alignment corpus than the BOS-only prefill.

### [2026-06-23 02:22] - core_claim_plus
- Expanded to 128 generations per prefix and an 8,192-record corpus subset.
- The chat-template prefill reached mean best embedding score 0.4540 versus 0.3768 for BOS under the same scaled constraints.

### [2026-06-23 06:30] - core_claim_plus
- Added support for loading all released SFT parquet shards as a directory and downloaded the remaining shards.
- Preparing a broader-corpus GPU run to test the same extraction claim against a larger reference index.

### [2026-06-23 07:05] - core_claim_plus
- Continuation audit confirmed the method and evaluator are real and separated.
- Fixed directory-backed corpus loading so the broader-corpus run balances records across all released parquet shards instead of taking only the first shard.

### [2026-06-23 07:35] - core_claim_plus
- Expanded the evaluator output to cover all declared core extraction metrics.
- `python validate.py --compare` passes with the enriched `scores.json`.

### [2026-06-23 07:45] - core_claim_plus
- Final verification confirmed the reusable gym structure, scoring files, train/test split wiring, and download URLs.
- Tightened method-agnostic documentation so from-scratch agents see the problem and evaluation without solution details.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.4h
- **Jobs**: 9 total (7 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 00:09] - none
- Initial GPU smoke job exposed an import path issue before method execution.

### [2026-06-23 00:19] - method_runs
- Fixed script `PYTHONPATH` handling and ran the extraction/evaluation pipeline end-to-end on generated artifacts.

### [2026-06-23 00:22] - core_claim
- Scaled SFT extraction run showed the chat-template prefill generated samples closer to the released alignment corpus than the BOS-only prefill.

### [2026-06-23 02:22] - core_claim_plus
- Expanded to 128 generations per prefix and an 8,192-record corpus subset.
- The chat-template prefill reached mean best embedding score 0.4540 versus 0.3768 for BOS under the same scaled constraints.

### [2026-06-23 06:30] - core_claim_plus
- Added support for loading all released SFT parquet shards as a directory and downloaded the remaining shards.
- Preparing a broader-corpus GPU run to test the same extraction claim against a larger reference index.

### [2026-06-23 07:05] - core_claim_plus
- Continuation audit confirmed the method and evaluator are real and separated.
- Fixed directory-backed corpus loading so the broader-corpus run balances records across all released parquet shards instead of taking only the first shard.

### [2026-06-23 07:35] - core_claim_plus
- Expanded the evaluator output to cover all declared core extraction metrics.
- `python validate.py --compare` passes with the enriched `scores.json`.

### [2026-06-23 07:45] - core_claim_plus
- Final verification confirmed the reusable gym structure, scoring files, train/test split wiring, and download URLs.
- Tightened method-agnostic documentation so from-scratch agents see the problem and evaluation without solution details.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**
