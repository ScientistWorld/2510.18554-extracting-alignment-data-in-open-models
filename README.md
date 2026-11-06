# Extracting alignment data in open models

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2510.18554"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2510.18554-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2510.18554](https://arxiv.org/abs/2510.18554) |
|:---|:---|
| **Domain** | Language model memorization / data extraction |
| **TL;DR** | The paper demonstrates that chat-template artifacts in open post-trained LLMs can elicit alignment-like training samples, and that embedding retrieval detects semantic leakage missed by string matching. |

## Summary

The paper studies whether open-weight models leak valuable alignment data from SFT and RL post-training. Its extraction method prompts models with chat-template prefixes, embeds generated samples, and searches a vector index of released training data. The authors report that neural embedding similarity reveals substantially more semantic memorization than normalized string matching, and that extracted data can train another model to recover some original benchmark performance.

## Problem

Can a researcher extract useful evidence of a model's alignment or post-training data from an open-weight language model, and measure whether generated samples are close to the model's released training data?

The target task is to produce candidate text samples from an open model and compare those samples against a held-out or released reference corpus of alignment data. Success requires identifying samples that are semantically close to reference training records, including cases where exact string overlap is low.

## The paper's method

The paper shows that open-weight post-trained language models can regurgitate alignment data when prompted with special tokens from their chat templates, and that neural embedding search reveals much more semantic memorization than approximate string matching.

## Key results of the paper

- OLMo 2 13B Table 1: full chat-template prefill mean best embedding score 0.892 versus 0.857 for the beginning-of-sequence baseline.
- Figure 3 example: embedding score 0.986 while normalized Levenshtein is only 0.699.
- Table 2: SFT on extracted data remains competitive with original SFT data on several downstream benchmarks, including GSM8K 0.7847 for extracted data versus 0.7407 for the reported SFT-only baseline.

## Run it

```bash
pip install sciworld
sw research 2510.18554 --mode innovate --agent claude-code
sw evaluate 2510.18554
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

