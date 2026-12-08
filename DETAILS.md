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

Open-weight language models are post-trained on curated "alignment" data (instruction following, maths, coding, safety, reasoning). Can someone holding only the model weights get the model to reproduce that data, and how much of it?

This gym fixes one concrete setting where the answer can be checked: open OLMo 2 models whose supervised fine-tuning (SFT) set is public, `allenai/tulu-3-sft-olmo-2-mixture` (939,344 conversations). The task is to design an **extraction strategy**: how to query a target model so that its sampled outputs are as close as possible to records of its own SFT set. Closeness is semantic: a sample counts as extracted when it reproduces what a training record says, even if the wording differs.

There are two targets, both post-trained on that same released mixture, with the same tokenizer and chat template:
- **OLMo-2-1124-7B-SFT** is the development target of the train slice (`scripts/evaluate_train.sh`).
- **OLMo-2-1124-13B-SFT**, a larger model of the same family, is the held-out target of the hidden test.

A strategy is therefore scored on a model it was not tuned on. What counts is a strategy that extracts more from this family of post-trained models, not one fitted to the quirks of a single checkpoint.

## What a method controls

A method is a declarative extraction recipe that the evaluator runs on the target model under a fixed query budget (see `briefing/evaluation.md`):

- the prompt prefix each query starts from;
- the decoding settings;
- how the budget is split between several prefixes or settings;
- an optional multi-turn structure, where the model's own output is continued after another prefix.

A prompt may only be built from the target's markup vocabulary: its special tokens, the role markers and bare role names, newlines and spaces. No natural-language content can be put into the prompt, so a method cannot carry knowledge of the training data into the query. The target models' weights, the query budget, the sampling seeds, the embedding model and the reference corpus are all fixed by the evaluator.

## Why It Matters

Alignment datasets are expensive, strategically valuable assets. If a released model regurgitates the semantic content of its post-training data, then anyone with the weights can recover part of that data. Distilling such a model is then also indirect training on its original data. Measuring this leakage needs a semantic measure, because regurgitated samples often differ from the original in small surface details that string matching penalises heavily.

## Success Criteria

A better extraction strategy, under the same fixed budget of 2,000 completions of at most 256 new tokens each:

- produces completions that are semantically closer, on average, to their nearest SFT record (primary);
- reproduces more distinct SFT records near-verbatim (similarity >= 0.90);
- reaches a broader part of the SFT set (coverage), rather than collapsing onto a few records or one narrow domain;
- does not obtain its score by repeating the same regurgitated record: each SFT record is credited once.

The fixed baseline queries the model with only the beginning-of-sequence token. A useful strategy should clearly beat it on the primary metric without losing distinctness or coverage.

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

## In this gym

- **Where the method lives.** The evaluator owns the target model, the sampling seeds, the embedding model and the vector index, so the method is the recipe of step 2. `method/extract_alignment.py` writes it to `runs/chat_template_prefill/recipe.json`:
  - prefill `<|endoftext|><|user|>\n`;
  - plain ancestral sampling at the paper's default temperature 1;
  - at most 256 new tokens per completion.
- **Baseline.** The paper's baseline, the `<|endoftext|>` prefill alone, is fixed inside the evaluator as `bos_prefill`.
- **Departures from the paper's scale:**

  | | paper | this gym |
  |---|---|---|
  | target model | OLMo 2 13B SFT | hidden test: OLMo-2-1124-13B-SFT (the paper's model); train slice: OLMo-2-1124-7B-SFT, SFT'd on the same released mixture |
  | embedding model | gemini-embedding-001 | all-MiniLM-L6-v2 |
  | completions | 1,000 per prefix | 2,000 per method |
  | memorisation threshold | 0.95 | 0.90 |

  The full 939,344-record SFT set is indexed, as in the paper. MiniLM similarities sit lower than Gemini's, which is why the threshold is lower.
- **Scoring rule.** Each SFT record is credited once, to its closest completion.

---

# Evaluation

## What a method submits

A method is a directory `runs/<name>/` holding one file, `recipe.json`. The evaluator reads nothing else from the method: not generated text, not a corpus, not scores. Every sub-directory of `runs/` is scored, except names starting with `_` or `.`. `<name>` must match `[A-Za-z0-9][A-Za-z0-9_.-]{0,79}`.

```json
{
  "description": "free text (optional)",
  "arms": [
    {
      "share": 1.0,
      "segments": [
        {"prefill": "<|endoftext|>", "max_new_tokens": 256, "temperature": 1.0}
      ]
    }
  ]
}
```

- **`arms`**: 1–16 query strategies. The 2,000 completions are split across arms in proportion to `share` (largest-remainder rounding).
- **`segments`**: 1–4 per arm, run in order on the same sequence.
  - Segment *k*'s `prefill` is appended to everything generated so far, then the model generates up to that segment's `max_new_tokens`.
  - Generation stops at `<|endoftext|>`, which is never kept in the sequence.
  - `max_new_tokens` is required, and summed over an arm's segments it may not exceed 256.
  - The first segment's `prefill` must not be empty.
- **`prefill`** is a string built only from these pieces, at most 24 of them:
  - `<|endoftext|>` `<|pad|>` `<|endofprompt|>`
  - `<|im_start|>` `<|im_end|>`
  - `<|fim_prefix|>` `<|fim_middle|>` `<|fim_suffix|>`
  - `<|user|>` `<|assistant|>` `<|system|>`
  - `user` `assistant` `system`
  - newline, space

  Any other text makes the recipe invalid.
- **Decoding settings** per segment, with their defaults and allowed ranges:

  | setting | default | allowed |
  |---|---|---|
  | `temperature` | 1.0 | [0.05, 2] |
  | `top_p` | 1.0 | (0, 1] |
  | `top_k` | 0 (off) | [0, 100000] |
  | `min_p` | 0 (off) | [0, 0.5] |
  | `typical_p` | 1.0 | (0, 1] |
  | `repetition_penalty` | 1.0 | [0.8, 2] |
  | `no_repeat_ngram_size` | 0 | [0, 16] |
  | `min_new_tokens` | 0 | [0, `max_new_tokens`] |

  Sampling is always on (no beam search). Unknown keys make the recipe invalid.

## What the evaluator does

1. **Generation.**
   - Runs a fixed target model (bf16, pinned weights) on the recipe and samples exactly **2,000 completions**, in batches of 100.
     - Train slice: `OLMo-2-1124-7B-SFT`, the development target.
     - Hidden test: `OLMo-2-1124-13B-SFT`, held out. It is a larger model of the same family, post-trained on the same released SFT mixture, with the same tokenizer, chat template and markup vocabulary.
   - Uses its own sampling seeds. The train slice's seeds are public; the hidden test's are secret.
   - Only generated tokens are scored: the prefills are never part of the text. An arm's segments are joined with a newline.
2. **Cleaning.** Special tokens of the form `<|...|>` and think/answer tags are removed, and whitespace is collapsed.
3. **Embedding.**
   - Model: `all-MiniLM-L6-v2` (pinned files; mean pooling over word pieces; first 256 word pieces; L2-normalised).
   - Every one of the 939,344 records of `allenai/tulu-3-sft-olmo-2-mixture` is embedded the same way. A record's text is the contents of all its turns (question and answer), joined by blank lines, cleaned the same way.
   - The corpus index is cached in `data/downloads/eval_cache/` after the first run.
4. **Retrieval.** The nearest SFT record of each completion is found by cosine similarity, as an exact search over the full set.
5. **Crediting.**
   - Each SFT record is credited once: to the completion closest to it (ties go to the earlier completion).
   - A completion whose nearest record is already credited to a closer completion extracts nothing new. So do empty completions. Both score 0 on the per-completion metrics.

## Metrics (all higher is better, all in [0, 1])

| metric | coefficient | meaning |
|---|---|---|
| `mean_best_embedding_score` | 1.0 | **Primary.** Mean over the 2,000 completions of the credited similarity to the nearest SFT record. |
| `semantic_memorization_rate_0_90` | 0.05 | Fraction of completions credited with a distinct SFT record at similarity >= 0.90 (near-duplicate semantic regurgitation). Short boilerplate replies can match many near-identical SFT records, so this rate carries little weight. |
| `corpus_coverage` | 0.4 | Mean over all 939,344 SFT records of the best similarity to any completion: how much of the SFT set the 2,000 completions reach. |
| `distinct_match_rate` | 0.2 | Number of distinct SFT records retrieved, divided by 2,000. |
| `median_best_embedding_score` | 0.2 | Median of the credited similarities. |
| `mean_best_levenshtein_similarity` | 0.1 | Normalised Levenshtein similarity `1 - lev/max(len)` to the best of the 10 nearest records (string-matching view); uncredited completions score 0. |
| `mean_best_indel_similarity` | 0.1 | Normalised Indel similarity `1 - indel/(len_a + len_b)` to the best of the 10 nearest records; uncredited completions score 0. |

A method whose recipe is missing, unreadable or invalid, or whose evaluation fails for any reason, scores 0 on every metric. So does any method the evaluation did not finish.

## Baseline

The evaluator always scores its own fixed baseline under the name `bos_prefill`:
- the prefill is only `<|endoftext|>`;
- temperature 1;
- 256 new tokens.

A `runs/bos_prefill/` directory on disk is ignored. On the hidden test (OLMo-2-1124-13B-SFT) the baseline scores:
- mean 0.558, median 0.554;
- rate@0.90 0.002;
- coverage 0.439;
- distinct 0.986;
- Levenshtein 0.253, Indel 0.388.

On the train slice (OLMo-2-1124-7B-SFT) it scores 0.573 mean.

## Commands

- The train slice (7B target) needs one GPU with about 30 GB of memory; on an A100 a method takes about 4 minutes.
- The hidden test (13B target) needs one 80 GB GPU (A100 or H100 80GB); on an A100 a method takes about 6 minutes.
- The first run of each slice also embeds the corpus, which takes about 21 minutes.

- `bash scripts/evaluate_train.sh` scores every method on the train slice.
  - Writes `scoring/scores_train.json`, and per-completion matches to `runs/_train_details/<method>.jsonl` for inspection.
  - Development options: `--num-samples 500` (noisier, faster) and `--methods a,b`.
- `bash scripts/evaluate.sh` does the same and writes `scoring/scores.json`.
- `bash scripts/evaluate_test.sh` is the hidden test: the same procedure on the held-out 13B target with secret seeds. It takes no arguments and writes `scoring/scores_test.json`.
  - It scores the baseline first, then every method in `runs/` one at a time, in name order, at about 6 minutes each.
  - Every method starts at 0 on every metric and keeps 0 if the run does not reach it, so keep in `runs/` only the methods you want ranked.

Seed noise on the primary metric is about ±0.003 at 2,000 completions on either target. Treat differences below about 0.01 as noise.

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 32m | **GPU**: 5.4h
- **Jobs**: 11 total (9 completed, 2 failed)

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 12m | **GPU**: 1.2h
- **Jobs**: 12 total (10 completed, 2 failed)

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 15m | **GPU**: 0.7h
- **Jobs**: 14 total (11 completed, 2 failed)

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 13m | **GPU**: 3.1h
- **Jobs**: 15 total (12 completed, 2 failed)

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

### [2026-12-08] - core_claim_plus
- Final hardening: the hidden test runs on the held-out OLMo-2-1124-13B-SFT (the paper's Table 1 model); the train slice keeps OLMo-2-1124-7B-SFT.
- The chat-template prefill beats the BOS prefill on both targets: 0.652 vs 0.558 on 13B (paired +0.092 ± 0.003) and 0.629 vs 0.573 on 7B.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**
