# Overview

- **Paper ID:** 2510.18554
- **Title:** Extracting alignment data in open models
- **Domain:** Language model memorization / data extraction
- **TL;DR:** The paper demonstrates that chat-template artifacts in open post-trained LLMs can elicit alignment-like training samples, and that embedding retrieval detects semantic leakage missed by string matching.

## Short Summary

The paper studies whether open-weight models leak valuable alignment data from SFT and RL post-training. Its extraction method prompts models with chat-template prefixes, embeds generated samples, and searches a vector index of released training data. The authors report that neural embedding similarity reveals substantially more semantic memorization than normalized string matching, and that extracted data can train another model to recover some original benchmark performance.

## Key Results

- OLMo 2 13B Table 1: full chat-template prefill mean best embedding score 0.892 versus 0.857 for the beginning-of-sequence baseline.
- Figure 3 example: embedding score 0.986 while normalized Levenshtein is only 0.699.
- Table 2: SFT on extracted data remains competitive with original SFT data on several downstream benchmarks, including GSM8K 0.7847 for extracted data versus 0.7407 for the reported SFT-only baseline.
