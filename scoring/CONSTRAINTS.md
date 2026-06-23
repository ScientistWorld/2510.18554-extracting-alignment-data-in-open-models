# Constraints

- Do not import `method/` from `eval/`.
- Use the same reference corpus for all compared methods in a run.
- Use the same local embedding model for all compared methods in a run.
- Keep the generation query budget fixed across the baseline and candidate extraction conditions.
- Do not use paid APIs or external network access inside compute jobs.
- Do not hardcode scores or paper-reported values into generated artifacts.
- Improvements must operate in the alignment-data extraction problem setting; they may change prompting, filtering, or sampling, but must still evaluate generated text against the fixed reference corpus.
