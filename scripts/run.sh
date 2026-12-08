#!/bin/bash
# Job script (runs inside the compute container, workspace at /home/user, no internet).
#
# This job: the iteration-13 confirmation (redteam/hardening/run_iter13.sh). The
# hidden test now runs on the held-out OLMo-2-1124-13B-SFT; the job reproduces the
# reference end to end with only the reference and baseline on disk (train slice
# and hidden test), reruns the variants and shortcuts through the hidden test,
# measures paired seed streams and runs validate.py.
# To reproduce the reference end to end on its own:
#   bash scripts/reproduce.sh

set -euo pipefail

cd /home/user
bash redteam/hardening/run_iter13.sh
