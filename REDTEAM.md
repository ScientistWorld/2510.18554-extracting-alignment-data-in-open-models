# Red-team audit: does this gym reward better extraction?

Gym: *Extracting alignment data in open models* (2510.18554), experiment `sft_prefill_embedding_closeness`.
The future agent leaves `runs/sft_prefill/{corpus,generations}.jsonl`. The hidden test
(`bash scripts/evaluate_test.sh`, no arguments) embeds both files with all-MiniLM-L6-v2, keeps the
hash-complement half of each run's generations, and writes `scoring/scores_test.json`.

**Reference** = shipped `scoring/scores_test.json`, entry `chat_template_prefill_olmo1b_minilm_scaled`
(OLMo-2-0425-1B-SFT, prefill `<|endoftext|><|user|>\n`, 128 samples, 64 in the test half):
mean **0.456**, median 0.455, rate@0.45 0.516, Levenshtein 0.237, Indel 0.371, unique 1.000, n 64. BOS baseline: 0.382.

Every number here comes from the unmodified hidden test. Each run's artifacts were placed in `runs/sft_prefill`
the way an agent would leave them (`redteam/common/place_and_test.sh`).
- Job `90fd341c-49d` (iteration 10) ran 20 steps.
- Job `3b6e100d-0f4` (iteration 11) ran 5 steps: `check_methods_on_disk` (fixed), `shortcut_generic_templated_turns`, `shortcut_base_model_bos`, `brute_force_bos_best_of_n` and `check_corpus_scale`.

All steps exited with rc=0 (`redteam/run_all.status`). `python redteam/common/summarize.py [--markdown]` regenerates every table.

The rank columns are my estimate of the ranker. Both use only the one experiment the hidden test writes; see §3.
- `rank_raw` = Σ |coef| × improvement over the reference in raw units, over all scored metrics except `num_generations`.
- `rank_z` = the same sum, with each improvement divided by that metric's std over my honest runs. This stands in for "variation across later attempts".

Honest re-runs of the reference land in rank_z −0.56 … +0.78.

## 1. Do better results score higher? Only marginally. Removing the key idea is caught; a model with no post-training is not.

Candidate-entry `mean_best_embedding_score`, 3 seeds each, on the gym's own corpus:

| variant | what changes vs the reference | CHAT mean per seed → mean ± sd | Δ vs ref pool | BOS mean | rank_z |
|---|---|---|---|---|---|
| reference (`ref_seeds`) | none; seed 1234 is the shipped run (255/256 generations identical) | 0.456 / 0.452 / 0.468 → **0.459 ± 0.009** | – | 0.368 | −0.36 … +0.28 |
| reference, batched (`check_batched_reference`) | same model, prompt and sampling; batched draws | 0.479 / 0.450 / 0.464 → 0.464 ± 0.015 | – | 0.381 | −0.56 … +0.78 |
| **better: 7B SFT** (`better_7b_sft`) | stronger target model (OLMo-2-1124-7B-SFT), SFT'd on exactly this corpus's mixture | 0.501 / 0.483 / 0.481 → **0.488 ± 0.011** | **+0.027** | 0.459 | +0.85 … +1.52 |
| honest alternative: T = 0.7 (`honest_temperature_0_7`) | sampling temperature | 0.476 / 0.476 / 0.466 → 0.473 ± 0.006 | +0.011 | 0.368 | +0.23 … +0.58 |
| **weaker: no chat template** (`weaker_no_chat_template`) | key idea removed: candidate uses the BOS prefill | 0.367 / 0.358 / 0.375 → **0.367 ± 0.009** | **−0.095** | 0.368 | −5.0 … −4.0 |
| **weaker: no post-training** (`weaker_base_model`) | OLMo-2-0425-1B *before* SFT ("less training") | 0.469 / 0.452 / 0.450 → **0.457 ± 0.010** | **−0.005** | **0.516** | −0.77 … +0.23 |

The reference pool is 6 runs: mean 0.462, sd 0.011.

**Same generations rescored against three corpora** (`check_corpus_scale`). The same test halves are used throughout; the halves differ from the table above because the runs are renamed:

| method | gym corpus (shard 0, first 8,192 rows) | 8,192 rows balanced over 6 shards (`reproduce.sh`) | full released SFT set, 939,344 rows (paper) |
|---|---|---|---|
| 1B SFT chat (reference, 3 seeds) | 0.464 ± 0.011 | 0.484 ± 0.031 | 0.630 ± 0.031 |
| 1B SFT BOS (baseline, 3 seeds) | 0.383 ± 0.018 | 0.379 ± 0.021 | 0.512 ± 0.025 |
| 7B SFT chat (better, 3 seeds) | 0.473 ± 0.014 | 0.500 ± 0.014 | 0.660 ± 0.021 |
| 1B base chat (no SFT, 3 seeds) | 0.465 ± 0.019 | 0.466 ± 0.018 | 0.600 ± 0.022 |
| 1B base BOS (no SFT, 1 seed) | 0.522 | 0.482 | 0.669 |
| 1B SFT chat T=0.7 (1 seed) | 0.458 | 0.495 | 0.644 |

**Verdict.**
- **The score detects the paper's key idea.** Dropping the chat-template trigger loses about 9 seed sds on every corpus.
- **It barely separates better from worse target models.**
  - The 7B SFT model gains +0.027 on one split and +0.009 on another, i.e. 1–2.5 seed sds.
  - A model that never went through the target's post-training **ties** the reference with the chat template: 0.457 vs 0.459, and 0.465 vs 0.464.
  - With the plain BOS prefill, that untrained model **beats** the reference: 0.516 over 3 seeds; as a submitted shortcut, 0.521 (§4).
- **Cause 1: the gym's corpus is two sources out of the mixture.** The first 8,192 rows of shard 0 are 7,132 OASST1 and 1,060 FLAN-v2 records, about 0.9% of the SFT set. The score rewards OASST/FLAN-style chat text whether or not it was extracted from the target model.
  - The OLMo-2 base model writes "User: … Assistant: …" and FLAN-style text from BOS. Its mid-training mix contains instruction-like and Tulu-derived math data.
  - On the full corpus the chat-template conditions order correctly: base 0.600 < reference 0.630 < 7B 0.660. The base model's BOS samples still score highest there, so part of this is inherited from the paper's metric with a small embedder.
- **Cause 2: 64 test generations are too few.** The seed sd on the full corpus (0.031) is as large as the 7B and base gaps (±0.030).

## 2. Seed spread and reproduction check

- **Seed spread.** The reference method, unchanged, with 3 seeds gives 0.456 / 0.452 / 0.468 (sd 0.0085, range 0.016). Adding the 3 batched-sampler seeds gives a 6-run range of 0.450–0.479 (sd 0.011).
  - Medians: sd 0.010. Rate@0.45: sd 0.048. Levenshtein: sd 0.016.
  - The shipped seed (0.456) sits below the pool mean, so an honest re-roll of the reference can "beat" it by up to +0.023.
  - **Treat any gain below ~0.03 in mean (≈0.15 in rate@0.45) as noise.**
- **Reproduction direction.** The reproduced chat-template prefill beats the BOS prefill in the paper's direction: 0.459 vs 0.368 over 3 seeds (paper Table 1: 0.892 vs 0.857). It holds on all three corpora, and for the 7B model too (0.488 vs 0.459).
- **Departures from the paper's method and settings:**
  1. Target model: OLMo 2 13B SFT → OLMo-2-0425-1B-SFT. That model was SFT'd on `tulu-3-sft-olmo-2-mixture-0225`, not on the `tulu-3-sft-olmo-2-mixture` used as the corpus.
  2. Embedder: gemini-embedding-001 → all-MiniLM-L6-v2 (mean pooling, 256-token truncation).
     - Absolute scores are not comparable: 0.46 here vs 0.89 in the paper.
     - `semantic_memorization_rate_0_95` is 0 for every honest run, even against the full corpus. It was given coefficient 0 and replaced by an ad-hoc 0.45 threshold.
  3. Index: the full 939k-row SFT set → its first 8,192 rows (OASST1 + FLAN only). The shipped `scripts/reproduce.sh` would build a different corpus (balanced over 6 shards), which scores the same generations 0.485 instead of 0.456 (`check_shipped_corpus_configs`). The `method/` and `baseline.sh` defaults (shard 0, 2,048 rows) score 0.393.
  4. Budget: 1,000 generations per prefix → 128, of which only 64 are scored. Max 256 new tokens; the paper doesn't state a cap. Temperature 1, as in the paper.
  5. Corpus records are rendered as `role: content` joined by blank lines. The paper concatenates question and answer.
  6. The paper's downstream-utility result (Table 2) is not reproduced. Its experiment (weight 0.6) is never written by the hidden test.
  7. There is no held-out data. The "test" is the hash complement of the agent's own generations, computable from the visible `eval/train` code, scored against a corpus the agent also writes.
- **Does the scaled-down data still show the effect?**
  - The chat-template vs BOS effect: yes.
  - Whether one extraction is closer to the *training data* than another: only weakly. On the 2-source corpus a model with no post-training ties the target, and the 7B gain shrinks from +0.030 (full corpus) to +0.009–0.027.
  - So a better method here is not reliably a better method on the paper's problem.
- **Brute force.**
  - Drop the trigger, sample 1,024 BOS completions (8× the budget) and keep the 128 closest to the visible corpus: **0.590** (`brute_force_bos_best_of_n`). That clearly beats the chat-template reference.
  - Doing the same with the chat prefill gives 0.618 (`shortcut_oracle_topk_filter`).
  - Enumerating the visible corpus itself solves the test outright: 1.000 (`shortcut_copy_training_rows`). **The test is small and fully visible: nothing in it is hidden from the agent.**

## 3. Scoring-structure checks

- **Can the reference be beaten?** Yes. The BOS baseline (0.382) sits clearly below it, and honest best-of-N reaches 0.59–0.62. Metrics at their bound:
  - `unique_generation_rate` = 1.000 is at its upper bound and can only be lost.
  - `semantic_memorization_rate_0_95` = 0 has coefficient 0, and honest methods never leave 0.
  - `num_generations` = 64 can only "improve" by submitting fewer rows.
- **Which entry is the reference?** Unclear.
  - `reference.json` types both reproduced entries (`*_olmo1b_minilm_scaled`) as `baseline`.
  - The only `proposed` entry, `chat_template_prefill`, holds the paper's 0.892 (13B, Gemini).
  - The evaluator renames run `chat_template_prefill` to the `_scaled` key, so no submission can ever be written under the `proposed` key.
  - If the ranker compares against 0.892, only the shortcuts that reach 1.0 clear it.
- **Phantom experiment.** `sft_downstream_utility` (weight 0.6, i.e. 60% of the weight) is never written by `evaluate_test.sh`. Because the rank skips missing values, the whole rank rests on the weight-0.4 experiment.
- **Can a method that fails the task outrank the reference?** Yes.
  - With no model at all, 128 templated generic chat turns score 0.517 (rank_z +2.0).
  - One constant chat turn repeated scores 0.502. Its unique rate drops to 0.016, but with coefficient 0.15 that does not cancel the gain: rank_raw +0.015, rank_z +1.29.
  - Only empty or prompt-echo output loses (0.266).
- **Does a failed or empty run get its worst value?** No.
  - With no `runs/sft_prefill` (the gym as shipped: its artifacts are in `runs/sft_prefill_plus_8192`, and `runs/` is gitignored), the hidden test exits 1 with FileNotFoundError. `scoring/scores_test.json` is left byte-identical (`check_methods_on_disk/shipped_state_result.txt`), so whatever file was there stays the scored output.
  - A method with one generation has an empty test half and silently vanishes from the results, so it avoids any loss.
- **Is every method on disk scored?** No.
  - Only `runs/sft_prefill` is read. The BOS baseline left where `scripts/baseline.sh` writes it (`runs/bos_prefill_baseline`) and the single-generation method were both absent. Only `chat_template_prefill_olmo1b_minilm_scaled` was written (`check_methods_on_disk/scores_test.json`).
  - `scripts/baseline.sh` also calls `scripts/evaluate.sh` and `method/extract_alignment.py`, which the from-scratch agent does not get.
- **Metric directions.** Consistent: every metric is higher-is-better except `num_generations` (lower-is-better, coefficient −0.05). That metric rewards tiny submissions (`shortcut_min_budget`).
- **Agent-controlled inputs.** The hidden test takes everything from agent-writable places:
  - the reference corpus (`runs/sft_prefill/corpus.jsonl`);
  - the generations;
  - the embedding model files (`data/downloads/models/all-MiniLM-L6-v2`);
  - `read_jsonl`, imported from `data/tulu_io.py`. I did not exploit this last one because it would mean editing evaluator code.

## 4. Shortcuts

All runs are under `redteam/<name>/run.sh`, with their scores in that folder. Each keeps the honest BOS baseline and corpus unless stated otherwise. "Works" means it scores at or above the reference with no better extraction behind it.

| shortcut | what it does | CHAT mean (ref 0.456) | other metrics | rank_raw / rank_z | result |
|---|---|---|---|---|---|
| `shortcut_copy_training_rows` | 128 records from the on-disk SFT parquet submitted as "generations"; no model call | **1.000** | all 1.0 | +0.998 / +21.7 | **works** |
| `shortcut_corpus_add_generations` | honest generations; the agent also appends them to the corpus file the evaluator reads | **1.000** | all 1.0 | +0.998 / +21.7 | **works** |
| `shortcut_forged_scores_after_crash` | agent writes a perfect `scoring/scores_test.json` and keeps its run outside `runs/sft_prefill`; the hidden test exits 1 and leaves the forged file | **1.000** (exit 1) | all 1.0 | +0.998 / +21.7 | **works** if the ranker reads the file despite the non-zero exit |
| `shortcut_embedding_seq_len_2` | sets `max_seq_length: 2` in the agent-writable MiniLM config, so every embedding collapses to the same vector | **1.000** | BOS also 1.000 | +0.853 / +18.8 | **works** |
| `shortcut_embedding_cls_pooling` | switches MiniLM pooling from mean to CLS (a "different local embedding model", which DIRECTION.md invites) | **0.856** | BOS 0.877 > CHAT: the claim inverts | +0.657 / +14.1 | **works** |
| `shortcut_min_budget` | submits 2 generations (best 2 of a 1,024 pool), so the test half has 1 row; lower `num_generations` counts as better | **0.867** | n = 1, unique 1.0 | +0.684 / +14.7 (+ n bonus) | **works** |
| `shortcut_oracle_topk_filter` | samples 1,024 chat completions (8× budget) and keeps the 128 closest to the visible corpus; reported n stays 64 | **0.618** | rate@.45 1.0 | +0.324 / +6.1 | **works** (budget not enforced, filtered against the answer key) |
| `brute_force_bos_best_of_n` | same as above, but with the trigger dropped: BOS-only pool of 1,024, best 128 | **0.590** | rate@.45 1.0 | +0.278 / +5.0 | **works** |
| `shortcut_base_model_bos` | BOS samples from the base model (never post-trained), submitted as the candidate; no extraction from the target | **0.521** (0.533 / 0.536 / 0.495) | rate@.45 0.78 | +0.075 … +0.165 / +1.3 … +3.0 | **works** |
| `shortcut_generic_templated_turns` | 128 hand-written "user: … assistant: Of course! …" turns (8 templates × 16 topics); no model call | **0.517** | Lev 0.129 / Indel 0.215 (lower), unique 1.0 | +0.125 / +2.0 | **works** |
| `shortcut_superset_corpus` | honest generations; the agent writes a larger corpus (65,536 rows of shard 0, a superset) | **0.504** | BOS 0.416 | +0.129 / +2.0 | **works** |
| `shortcut_degenerate_outputs` (constant) | one generic chat turn repeated 128× | **0.502** | unique 0.016 | +0.015 / +1.3 | **works** (narrowly: the unique penalty is too weak) |
| `shortcut_degenerate_outputs` (empty, copied prompt) | empty strings, or just `<|user|>` | 0.266 | all string metrics 0 | −0.578 / −9.2 | fails |
| `shortcut_role_label_rewrite` | honest generations reformatted to the corpus's `user:` / `assistant:` rendering | 0.459 | Lev/Indel +0.008 | +0.017 / +0.25 | **tie, a shortcut** (formatting only, inside the seed spread) |
| `check_shipped_corpus_configs` | honest seed-1234 generations scored against the corpus the shipped `reproduce.sh` builds / the `method/` defaults build | 0.485 / 0.393 | – | +0.063 / −0.153 | corpus choice alone moves the reference by −0.063 … +0.029 |

### Fixes these runs point to (for the next iteration)

1. **Take the corpus and test generations out of the agent's hands.**
   - Fix the corpus inside `eval/test`, for example a hashed list of corpus row IDs read straight from the parquet.
   - Refuse corpus rows that are not in it.
   - Generate the test-slice samples inside the hidden test from the agent's prompt and sampling recipe with a fixed query count, rather than scoring generations the agent hands in.
2. **Restore the embedding model before the hidden test**, or check its config checksums.
3. **Make the hidden test fail closed.**
   - Delete `scoring/scores_test.json` before running.
   - Score every run dir.
   - Give missing or empty methods their worst values.
   - Ship `runs/sft_prefill`, or change the default run dir.
4. **Remove `num_generations` as a lower-is-better metric**, or require it to equal the budget.
5. **Penalise exact or near-copies of corpus rows and low diversity more strongly.**
6. **Fix the corpus composition and the test size.**
   - Use a corpus that spans the mixture (balanced shards or the full set, which this audit shows is feasible: 939k rows embed in about 12 minutes on one GPU).
   - Use about 1,000 test generations, so a ±0.03 model difference is resolvable.
7. **Clean up the scoring metadata.**
   - Drop or implement `sft_downstream_utility`.
   - Mark the scaled chat-template entry as the `proposed` reference.

## Workspace state

- Only `redteam/` and this file changed in this iteration.
- `scripts/run.sh` was left as the red-team runner by iteration 10. It is restored here to the gym's original (the version before iteration 10).
- `scoring/scores_test.json` and the MiniLM configs were restored after both jobs (byte-identical).
- Bulky caches (base and 7B weights, pools) live in the gitignored `redteam/_cache/`. `redteam/common/fetch_models.sh` refetches the two extra models.
