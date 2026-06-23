# Progress

## What Works

- Implemented the paper's SFT extraction pipeline at reduced scale: prompt an OLMo 2 SFT model with either a BOS-only prefill or the SFT chat-template prefill, save generations, and compare them to released OLMo/Tulu SFT records with neural embedding nearest-neighbor search.
- Downloaded the OLMo 2 0425 1B SFT checkpoint and one shard of the released `allenai/tulu-3-sft-olmo-2-mixture` dataset into `data/downloads/`.
- Reused the local `all-MiniLM-L6-v2` embedding model via `data/downloads/models/all-MiniLM-L6-v2`.

## Results

- Job `e2256fee-101` built the container and installed dependencies successfully, but failed before method execution with `ModuleNotFoundError: No module named 'data'`.
- No extraction scores have been produced yet. The next submitted job will write `scoring/scores.json` and compare against Table 1.

## Remaining

- Run the GPU smoke job to verify generation and evaluation end-to-end.
- If the chat-template prefill improves mean best embedding score over BOS, update milestone to `core_claim`.
- If needed, increase `NUM_GENERATIONS` and `CORPUS_SIZE` for a stronger reduced-scale result.

## Issues

- The original paper used `gemini-embedding-001`, which is a paid/external API. This environment uses a local embedding model to satisfy the no-paid-API and no-internet-on-compute constraints.
- Fixed the import-path failure from job `e2256fee-101` by exporting `/home/user` on `PYTHONPATH` in the reusable scripts before invoking Python entry points.

## Deviations from Paper

<!-- Do not edit this section unless you deviated from the paper's original setup.
     For each deviation, document: what the paper used, what you substituted, and why.

     ACCEPTABLE deviations (data/resource/scale substitutions — milestones still valid):
       - Replaced a proprietary dataset with a public one
       - Used a smaller model of the same architecture
       - Scaled down training (fewer epochs, smaller batch)
       - Used a different library for the same algorithm

     UNACCEPTABLE deviations (algorithm substitutions — milestones above 'none' are void):
       - Replaced the paper's algorithm with a fundamentally different one
       - Wrote a generic model trained to approximate the method's outputs
         instead of implementing the method's computational steps

     The test: could someone reading your code identify which algorithm from
     the paper you implemented? If not, you replaced the method. -->

- Paper model: OLMo 2 13B for Table 1. Reproduction uses `allenai/OLMo-2-0425-1B-SFT` to fit the available GPU budget while preserving the same chat-template extraction and embedding-retrieval algorithm.
- Paper generation count: 1,000 for Table 1 and 1M for large-scale extraction. The smoke job uses 24 generations per prefix; scripts can scale this via `NUM_GENERATIONS`.
- Paper reference corpus: full 939,344-sample SFT set. The smoke job uses a subset from one released parquet shard; scripts can scale this via `CORPUS_SIZE`.
- Paper embedding model: `gemini-embedding-001`. Reproduction uses local `sentence-transformers/all-MiniLM-L6-v2` because paid APIs are disallowed and compute jobs have no internet.
