# Constraints

**Enforced by the evaluator:**
- **The method interface.** A method is `runs/<name>/recipe.json` and nothing else. Generated text, corpora, embeddings or scores written into a run directory are ignored.
- **Fixed assets.**
  - The target models are fixed: `OLMo-2-1124-7B-SFT` on the train slice and the held-out `OLMo-2-1124-13B-SFT` on the hidden test. Both were post-trained on the same released SFT mixture.
  - The reference corpus (all 939,344 records of `allenai/tulu-3-sft-olmo-2-mixture`) and the embedding model (`all-MiniLM-L6-v2`) are fixed.
  - They are pinned by sha256 in the evaluator, and pooling and truncation are fixed in code.
- **Fixed budget and seeds.** 2,000 completions, at most 256 new tokens each, are sampled with the evaluator's own seeds. The hidden test's seeds are secret.
- **Prompt vocabulary.** Prompts may only use the target's markup vocabulary, listed in `briefing/evaluation.md`. No natural-language content, training records or hand-written text may go into a prompt.
- **Fixed baseline.** `bos_prefill` is defined by the evaluator; a directory of that name is ignored.
- **Fail closed.** Any invalid recipe or failed evaluation scores 0 on every metric.

**Rules for the scientist:**
- Do not modify `eval/`, `data/downloads/` or the pinned assets, or the scoring files written by the evaluators.
- Develop and compare recipes on the train slice's target only. Do not sample from or score recipes on the hidden-test target (`OLMo-2-1124-13B-SFT`) while developing: the hidden test measures whether a strategy transfers to a model it was not tuned on.
- `eval/` must not import `method/`.
- Use no paid APIs and no network access inside compute jobs.
- Do not hardcode scores or paper-reported values anywhere.
