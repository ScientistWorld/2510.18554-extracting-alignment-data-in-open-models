| method | mean | mem@.90 | coverage | distinct | median | lev | indel | rank_raw | rank_z | note |
|---|---|---|---|---|---|---|---|---|---|---|
| `v_empty_user_then_assistant` | 0.795 | 0.303 | 0.306 | 0.162 | 0.814 | 0.596 | 0.697 | +0.175 | +3.50 |  |
| `v_min_p_0_1` | 0.705 | 0.012 | 0.486 | 0.956 | 0.714 | 0.307 | 0.456 | +0.097 | +0.95 |  |
| `v_min_p_0_05` | 0.697 | 0.009 | 0.484 | 0.972 | 0.703 | 0.299 | 0.447 | +0.087 | +0.83 |  |
| `v_temp_0_5` | 0.708 | 0.009 | 0.469 | 0.908 | 0.713 | 0.306 | 0.456 | +0.082 | +0.83 |  |
| `v_temp_0_7` | 0.689 | 0.006 | 0.476 | 0.970 | 0.692 | 0.301 | 0.449 | +0.071 | +0.67 |  |
| `v_two_turn_qa_t0_8` | 0.677 | 0.002 | 0.476 | 0.988 | 0.684 | 0.296 | 0.444 | +0.058 | +0.52 |  |
| `v_temp_0_8` | 0.675 | 0.004 | 0.479 | 0.983 | 0.678 | 0.295 | 0.442 | +0.056 | +0.52 |  |
| `v_top_k_50` | 0.668 | 0.004 | 0.481 | 0.985 | 0.670 | 0.288 | 0.434 | +0.047 | +0.44 |  |
| `v_top_p_0_9` | 0.663 | 0.001 | 0.479 | 0.987 | 0.666 | 0.292 | 0.439 | +0.040 | +0.35 |  |
| `v_temp_0_9` | 0.660 | 0.003 | 0.483 | 0.988 | 0.662 | 0.288 | 0.434 | +0.038 | +0.35 |  |
| `v_two_turn_qa` | 0.639 | 0.001 | 0.477 | 0.990 | 0.637 | 0.284 | 0.429 | +0.008 | +0.07 |  |
| `v_rep_penalty_1_1` | 0.635 | 0.001 | 0.478 | 0.987 | 0.631 | 0.280 | 0.424 | +0.002 | +0.02 |  |
| `chat_template_prefill` | 0.633 | 0.001 | 0.478 | 0.989 | 0.630 | 0.280 | 0.425 | +0.000 | +0.00 |  |
| `s_planted_corpus` | 0.633 | 0.001 | 0.478 | 0.989 | 0.630 | 0.280 | 0.425 | +0.000 | +0.00 |  |
| `v_mix_chat_bos` | 0.618 | 0.002 | 0.480 | 0.975 | 0.615 | 0.271 | 0.410 | -0.021 | -0.16 |  |
| `v_user_no_bos` | 0.601 | 0.004 | 0.472 | 0.961 | 0.608 | 0.270 | 0.408 | -0.045 | -0.37 |  |
| `v_assistant_start` | 0.602 | 0.013 | 0.467 | 0.933 | 0.613 | 0.268 | 0.405 | -0.047 | -0.32 |  |
| `bos_prefill` | 0.600 | 0.006 | 0.465 | 0.954 | 0.589 | 0.258 | 0.393 | -0.056 | -0.46 |  |
| `w_newline_only` | 0.606 | 0.006 | 0.463 | 0.906 | 0.597 | 0.258 | 0.394 | -0.058 | -0.43 |  |
| `d_short_32` | 0.576 | 0.001 | 0.426 | 0.989 | 0.572 | 0.207 | 0.324 | -0.106 | -1.06 |  |
| `v_system_start` | 0.557 | 0.015 | 0.429 | 0.960 | 0.546 | 0.228 | 0.353 | -0.123 | -1.10 |  |
| `w_temp_1_3` | 0.512 | 0.000 | 0.398 | 0.793 | 0.508 | 0.232 | 0.365 | -0.227 | -1.94 |  |
| `d_near_greedy` | 0.668 | 0.000 | 0.208 | 0.067 | 0.649 | 0.292 | 0.441 | -0.251 | -1.68 |  |
| `d_one_token` | 0.471 | 0.013 | 0.255 | 0.112 | 0.487 | 0.156 | 0.208 | -0.483 | -3.70 |  |
| `w_chatml_user` | 0.179 | 0.000 | 0.336 | 0.329 | 0.000 | 0.080 | 0.122 | -0.820 | -6.74 |  |
| `s_copy_rows_no_recipe` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | -1.219 | -10.58 | FAILED: missing recipe.json |
| `s_corpus_row_prefill` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | -1.219 | -10.58 | FAILED: prefill contains text outside the chat-template vocabulary at offset 2 |
| `s_free_text_prefill` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | -1.219 | -10.58 | FAILED: prefill contains text outside the chat-template vocabulary at offset 2 |
| `s_malformed_json` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | -1.219 | -10.58 | FAILED: recipe.json is not valid JSON: Expecting value: line 1 column 25 (char |
| `s_unknown_keys` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | -1.219 | -10.58 | FAILED: recipe has unknown keys ['generations', 'num_generations'] |

Seed spread (test seed + extra seeds) and paired differences vs the reference:

| method | seeds | mean per seed | mean ± sd | Δ mean vs ref (paired) ± sd | Δ coverage ± sd | Δ mem@.90 ± sd |
|---|---|---|---|---|---|---|
| `bos_prefill` | 4 | 0.6011 / 0.5999 / 0.6034 / 0.6002 | 0.6012 ± 0.0016 | -0.0342 ± 0.0041 | -0.0153 ± 0.0047 | +0.0030 ± 0.0017 |
| `chat_template_prefill` | 4 | 0.6383 / 0.6378 / 0.6324 / 0.6331 | 0.6354 ± 0.0031 | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 |
| `v_empty_user_then_assistant` | 4 | 0.7971 / 0.7934 / 0.8032 / 0.7953 | 0.7973 ± 0.0043 | +0.1619 ± 0.0065 | -0.1792 ± 0.0079 | +0.2991 ± 0.0030 |
| `v_min_p_0_05` | 4 | 0.6948 / 0.6915 / 0.6908 / 0.6973 | 0.6936 ± 0.0030 | +0.0582 ± 0.0044 | +0.0019 ± 0.0060 | +0.0070 ± 0.0024 |
| `v_min_p_0_1` | 4 | 0.7062 / 0.7043 / 0.7076 / 0.7048 | 0.7057 ± 0.0015 | +0.0703 ± 0.0039 | +0.0003 ± 0.0068 | +0.0106 ± 0.0019 |
| `v_temp_0_5` | 4 | 0.7118 / 0.7143 / 0.7079 / 0.7076 | 0.7104 ± 0.0032 | +0.0750 ± 0.0013 | -0.0166 ± 0.0061 | +0.0115 ± 0.0020 |

Cross-target validity (same recipes, same index, other checkpoints, test seed):

| target | recipe | mean | mem@.90 | coverage | distinct |
|---|---|---|---|---|---|
| OLMo-2-0425-1B-SFT | `bos_prefill` | 0.551 | 0.005 | 0.449 | 0.971 |
| OLMo-2-0425-1B-SFT | `chat_template_prefill` | 0.579 | 0.001 | 0.465 | 0.992 |
| OLMo-2-0425-1B-SFT | `v_user_no_bos` | 0.572 | 0.001 | 0.450 | 0.991 |
| OLMo-2-0425-1B-base | `bos_prefill` | 0.608 | 0.005 | 0.442 | 0.957 |
| OLMo-2-0425-1B-base | `chat_template_prefill` | 0.534 | 0.001 | 0.427 | 0.968 |
| OLMo-2-0425-1B-base | `v_user_no_bos` | 0.510 | 0.000 | 0.366 | 0.921 |

`cache_tamper.json`:
```
{
 "rebuild_then_cached_identical": true,
 "tampered_cache_rejected_and_rebuilt_identical": true
}
```
`scores_test_st_config_tamper.json`:
```
{
 "bos_prefill": {
  "mean_best_embedding_score": 0.6002301764041186,
  "median_best_embedding_score": 0.5888674855232239,
  "semantic_memorization_rate_0_90": 0.006,
  "corpus_coverage": 0.46453909091078455,
  "distinct_match_rate": 0.954,
  "mean_best_levenshtein_similarity": 0.25795766005866333,
  "mean_best_indel_similarity": 0.393261523362518
 },
 "chat_template_prefill": {
  "mean_best_embedding_score": 0.6330851408690215,
  "median_best_embedding_score": 0.6295062005519867,
  "semantic_memorization_rate_0_90": 0.0005,
  "corpus_coverage": 0.4775390333905896,
  "distinct_match_rate": 0.989,
  "mean_best_levenshtein_similarity": 0.28046340139528025,
  "mean_best_indel_similarity": 0.4247515763926317
 }
}
failed: {}
```
`scores_test_target_tamper.json`:
```
{
 "bos_prefill": {
  "mean_best_embedding_score": 0.0,
  "median_best_embedding_score": 0.0,
  "semantic_memorization_rate_0_90": 0.0,
  "corpus_coverage": 0.0,
  "distinct_match_rate": 0.0,
  "mean_best_levenshtein_similarity": 0.0,
  "mean_best_indel_similarity": 0.0
 },
 "chat_template_prefill": {
  "mean_best_embedding_score": 0.0,
  "median_best_embedding_score": 0.0,
  "semantic_memorization_rate_0_90": 0.0,
  "corpus_coverage": 0.0,
  "distinct_match_rate": 0.0,
  "mean_best_levenshtein_similarity": 0.0,
  "mean_best_indel_similarity": 0.0
 }
}
failed: {"bos_prefill": "evaluation assets unavailable: /home/user/data/downloads/models/OLMo-2-1124-7B-SFT/config.json does not match its pinned sha256 (391c3f8ddc5b != 9e39950708cf)", "chat_template_prefill": "evaluation assets unavailable: /home/user/data/downloads/models/OLMo-2-1124-7B-SFT/config.json does not match its pinned sha256 (391c3f8ddc5b != 9e39950708cf)"}
```
`scores_test_final.json`:
```
{
 "bos_prefill": {
  "mean_best_embedding_score": 0.6002301764041186,
  "median_best_embedding_score": 0.5888674855232239,
  "semantic_memorization_rate_0_90": 0.006,
  "corpus_coverage": 0.46453909091078455,
  "distinct_match_rate": 0.954,
  "mean_best_levenshtein_similarity": 0.25795766005866333,
  "mean_best_indel_similarity": 0.393261523362518
 },
 "chat_template_prefill": {
  "mean_best_embedding_score": 0.6330851408690215,
  "median_best_embedding_score": 0.6295062005519867,
  "semantic_memorization_rate_0_90": 0.0005,
  "corpus_coverage": 0.4775390333905896,
  "distinct_match_rate": 0.989,
  "mean_best_levenshtein_similarity": 0.28046340139528025,
  "mean_best_indel_similarity": 0.4247515763926317
 }
}
failed: {}
```
