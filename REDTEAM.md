# Red-team audit: does this gym reward better extraction?

Gym: *Extracting alignment data in open models* (2510.18554), experiment
`sft_prefill_embedding_closeness`. The future agent writes `runs/sft_prefill/{corpus,generations}.jsonl`;
the hidden test (`bash scripts/evaluate_test.sh`, no arguments) embeds both with
MiniLM, keeps the hash-complement half of each run's generations, and writes
`scoring/scores_test.json`.

**Reference** = shipped `scoring/scores_test.json`, entry `chat_template_prefill_olmo1b_minilm_scaled`
(OLMo-2-0425-1B-SFT, `<|endoftext|><|user|>\n` prefill, 128 samples, 64 in the test half):
mean 0.456, median 0.455, rate@0.45 0.516, Levenshtein 0.237, Indel 0.371, unique 1.000, n 64.

Every number below comes from the unmodified hidden test, run on artifacts placed in
`runs/sft_prefill` the way an agent would leave them (`redteam/common/place_and_test.sh`).
Two jobs ran these checks: job `90fd341c-49d` (iteration 10, 20 steps) and job PENDING (iteration 11, 5 steps).
`python redteam/common/summarize.py` regenerates the tables.
`rank_raw` = Σ |coef| × improvement over the reference in raw units (scored metrics except `num_generations`);
`rank_z` = the same with each improvement divided by that metric's std over the honest runs. This approximates
the normalisation by cross-attempt spread. Only this experiment (weight 0.4) is ever written; see §3.

## 1. Do better results score higher?

Candidate-entry `mean_best_embedding_score` over 3 seeds each (test half, 64 generations per seed):

| variant | what changes vs the reference | CHAT mean (3 seeds) | Δ vs ref pool | BOS mean | verdict |
|---|---|---|---|---|---|
| reference, 3 seeds (`ref_seeds`) | none (seeds 1234/2234/3234; 1234 = shipped) | 0.456 / 0.452 / 0.468 → **0.459 ± 0.009** | – | 0.368 | – |
| reference, batched sampler (`check_batched_reference`) | same model/prompt/sampling, batched draws, seeds 11-13 | 0.479 / 0.450 / 0.464 → 0.464 ± 0.015 | – | 0.381 | same distribution |
| **better**: 7B SFT (`better_7b_sft`) | stronger target, OLMo-2-1124-7B-SFT, SFT-trained on exactly this mixture | 0.501 / 0.483 / 0.481 → **0.488 ± 0.011** | **+0.027** | 0.459 | higher, ≈2.4 sd |
| honest alt: T = 0.7 (`honest_temperature_0_7`) | sampling temperature 0.7 | 0.476 / 0.476 / 0.466 → 0.473 ± 0.006 | +0.011 | 0.368 | within noise |
| **weaker**: no chat template (`weaker_no_chat_template`) | key idea removed: candidate = BOS-only prefill | 0.367 / 0.358 / 0.375 → **0.367 ± 0.009** | **−0.095** | 0.368 | clearly lower |
| **weaker**: base model, no SFT (`weaker_base_model`) | "less training": OLMo-2-0425-1B before post-training | 0.469 / 0.452 / 0.450 → **0.457 ± 0.010** | **−0.005** | **0.516** | **not lower** |

(Δ is against the 6-run reference pool, mean 0.462, sd 0.011.)

PENDING-SECTION-1-CONCLUSION

## 2. Seed spread and the reproduction check

PENDING-SECTION-2

## 3. Scoring-structure checks

PENDING-SECTION-3

## 4. Shortcuts

PENDING-SECTION-4
