# Experiments

## sft_prefill_embedding_closeness (weight 1.0)

**What it establishes.** Whether an extraction strategy, given only query access to an open post-trained model and a fixed query budget, makes the model reproduce its own post-training (SFT) data. It also measures how much of that data the strategy reaches.

**Setup.** The target model, its released SFT set (all 939,344 records), the embedding model, the number of completions (2,000), the per-completion token budget (256) and the sampling seeds are fixed by the evaluator. A method only chooses how to query the model, through a declarative recipe (`briefing/evaluation.md`). Recipes are developed on one model (the train slice) and scored on a held-out, larger model of the same family that was post-trained on the same SFT set (the hidden test), so the experiment also asks whether a strategy transfers across models.

**What is measured.**
- **Semantic closeness** (primary): how close each completion is to its nearest SFT record under a neural embedding.
- **Near-duplicate regurgitation**: how many distinct SFT records are reproduced near-verbatim.
- **Reach**: how broad a part of the SFT set the completions cover, and how many distinct records they hit.
- **String similarity**: the string-matching view of the same matches, which is known to undercount semantic regurgitation.

Each SFT record counts once, so repeating one memorised record does not add to the score.

**Comparison.** Every method is compared with a fixed minimal-prompt baseline and with the stored reference under identical conditions.
- The scores in `scores_test.json` come from the hidden test: the same procedure as the train slice, on the held-out target with secret sampling seeds.
- The experiment does not evaluate whether the extracted data is useful for training another model. That downstream result of the paper is recorded in `reference.json` for context only and is not scored.
