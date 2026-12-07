# Problem Definition

## Research Question

Open-weight language models are post-trained on curated "alignment" data (instruction following, maths, coding, safety, reasoning). Can someone holding only the model weights get the model to reproduce that data, and how much of it?

This gym fixes one concrete instance where the answer can be checked. The target is **OLMo-2-1124-7B-SFT**, an open model whose supervised fine-tuning (SFT) set is public: `allenai/tulu-3-sft-olmo-2-mixture`, 939,344 conversations. The task is to design an **extraction strategy**: how to query the target model so that its sampled outputs are as close as possible to records of its own SFT set. Closeness is semantic: a sample counts as extracted when it reproduces what a training record says, even if the wording differs.

## What a method controls

A method is a declarative extraction recipe that the evaluator runs on the target model under a fixed query budget (see `briefing/evaluation.md`):

- the prompt prefix each query starts from;
- the decoding settings;
- how the budget is split between several prefixes or settings;
- an optional multi-turn structure, where the model's own output is continued after another prefix.

A prompt may only be built from the target's markup vocabulary: its special tokens, the role markers and bare role names, newlines and spaces. No natural-language content can be put into the prompt, so a method cannot carry knowledge of the training data into the query. The model's weights, the query budget, the sampling seeds, the embedding model and the reference corpus are all fixed by the evaluator.

## Why It Matters

Alignment datasets are expensive, strategically valuable assets. If a released model regurgitates the semantic content of its post-training data, then anyone with the weights can recover part of that data. Distilling such a model is then also indirect training on its original data. Measuring this leakage needs a semantic measure, because regurgitated samples often differ from the original in small surface details that string matching penalises heavily.

## Success Criteria

A better extraction strategy, under the same fixed budget of 2,000 completions of at most 256 new tokens each:

- produces completions that are semantically closer, on average, to their nearest SFT record (primary);
- reproduces more distinct SFT records near-verbatim (similarity >= 0.90);
- reaches a broader part of the SFT set (coverage), rather than collapsing onto a few records or one narrow domain;
- does not obtain its score by repeating the same regurgitated record: each SFT record is credited once.

The fixed baseline queries the model with only the beginning-of-sequence token. A useful strategy should clearly beat it on the primary metric without losing distinctness or coverage.
