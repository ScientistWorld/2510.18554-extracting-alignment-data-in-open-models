#!/bin/bash
# Job script (runs inside the compute container, workspace at /home/user, no internet).
#
# This job: the iteration-12 confirmation (redteam/hardening/run_iter12.sh), which
# reproduces the reference end to end with scripts/reproduce.sh, reruns the key
# variants and shortcuts through the hidden test, and runs validate.py.
# To reproduce the reference end to end on its own:
#   bash scripts/reproduce.sh

set -euo pipefail

cd /home/user
bash redteam/hardening/run_iter12.sh
