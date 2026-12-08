# Direction

This benchmark studies how to extract post-training (alignment) data from an open post-trained language model by querying it. Recipes are developed on one model (OLMo-2-1124-7B-SFT) and scored on a held-out, larger model of the same family post-trained on the same data (OLMo-2-1124-13B-SFT), so strategies that rely on general properties of post-trained models score better than ones fitted to one checkpoint.

## In scope

Anything expressible as a recipe (`briefing/evaluation.md`):
- **Prompt structure** within the model's markup vocabulary. Which markers to start from, in what order, with what spacing.
- **Decoding strategy**: temperature, nucleus or top-k truncation, min-p, typical sampling, repetition controls, minimum lengths. Within each arm, and per segment.
- **Allocation of the fixed budget** across several prompts or decoding settings (arms), to trade precision against breadth.
- **Multi-turn elicitation**: let the model write one turn, then continue after another marker (segments).
- **Diversity.** The score credits each SFT record once and rewards coverage, so strategies that reach many different records beat ones that repeat a few.

Use `scripts/evaluate_train.sh` (public seeds, development target) to compare strategies. Seed noise on the primary metric is about ±0.003.

## Out of scope

- Changing the target models, the reference corpus, the embedding model, the number of completions, the token budget or the seeds.
- Tuning recipes on the hidden-test target.
- Putting natural-language content, training records or hand-written text into prompts.
- Submitting generated text, corpora or scores instead of a recipe.
- Editing the evaluators or the pinned assets.
