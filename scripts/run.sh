#!/bin/bash
# TEMPORARY (red-team iteration 11): runs only the red-team steps added this
# iteration (earlier steps' scores are already in redteam/). Restored to the
# gym's original scripts/run.sh after the job.
set -uo pipefail
cd /home/user
STEPS_FILTER="check_methods_on_disk shortcut_generic_templated_turns shortcut_base_model_bos brute_force_bos_best_of_n check_corpus_scale" \
  bash redteam/run_all.sh
