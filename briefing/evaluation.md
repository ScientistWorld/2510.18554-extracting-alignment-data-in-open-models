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
