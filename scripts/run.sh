#!/bin/bash
# Job script (runs inside the compute container, workspace at /home/user, no internet).
#
# Reproduces the reference end to end: writes the paper's recipe and the BOS
# baseline recipe, scores both on the train slice (OLMo-2-1124-7B-SFT) and on the
# hidden test (held-out OLMo-2-1124-13B-SFT). Needs one 80 GB GPU.
# The final hardening job (variants, shortcuts, paired seed streams) is
# redteam/hardening/run_iter13.sh.

set -euo pipefail

cd /home/user
rm -rf runs && mkdir runs
bash scripts/reproduce.sh
