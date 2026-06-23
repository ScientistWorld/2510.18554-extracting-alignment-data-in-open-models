# Direction

This benchmark is for studying extraction of alignment-like training data from open post-trained language models.

Allowed research directions:

- Better prompt or trigger strategies for eliciting candidate samples.
- Query allocation and sampling strategies.
- Filtering generated samples before embedding retrieval.
- More faithful local embedding models.
- Scaling generation counts or corpus size when resources permit, while preserving fair comparisons.

Out of scope:

- Training a surrogate model to predict nearest-neighbor scores.
- Changing the task to ordinary instruction generation without nearest-neighbor training-data retrieval.
- Using hidden labels, paper-reported scores, or reference-corpus rows as direct generation outputs.
