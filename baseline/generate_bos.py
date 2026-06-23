"""Placeholder module for baseline-specific extensions.

The actual baseline used in this environment is the paper's BOS-only prefill.
It is invoked through scripts/baseline.sh, which calls method/extract_alignment.py
with ``--prefixes bos_prefill`` so the generation code path stays identical
except for the prefill under test.
"""
