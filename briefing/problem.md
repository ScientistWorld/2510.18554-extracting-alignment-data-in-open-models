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
