# Paper's Method

## Key Contribution

The paper shows that open-weight post-trained language models can regurgitate alignment data when prompted with special tokens from their chat templates, and that neural embedding search reveals much more semantic memorization than approximate string matching.

## Approach

The extraction pipeline has two computational stages:

1. Build a vector index over the released post-training dataset by embedding each training sample, after stripping special tokens.
2. Prompt the open model with the beginning of its chat template, sample many completions, embed each completion, and retrieve the nearest training sample by dot product between normalized embeddings.

For OLMo 2 SFT extraction, the paper compares a beginning-of-sequence prefill against:

```text
<|endoftext|><|user|>
```

The paper defines semantic memorization using embedding similarity at threshold 0.95. It also reports normalized Levenshtein and Indel similarities, using 0.90 as the string-match threshold, and argues that string matching undercounts semantic extraction.

## Main Claims

- Primary: chat-template prefixes elicit generations that are closer to post-training data than a minimal beginning-of-sequence prefill.
- Primary: embedding-based retrieval detects semantic memorization missed by string matching.
- Secondary: extracted data can be reused for post-training and recover meaningful downstream performance.
- Secondary: reinforcement-learning post-training data can also be regurgitated.

This reproduction focuses on the first two claims for the SFT setting.
