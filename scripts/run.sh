#!/bin/bash
# Job script (runs inside the compute container, workspace at /home/user, no internet).
#
# This iteration: the hardening confirmation job (redteam/hardening/run_confirm.sh), which
# ends by regenerating the reference scores with scripts/evaluate_test.sh and
# scripts/evaluate_train.sh. To reproduce the reference end to end instead:
#   bash scripts/reproduce.sh

set -euo pipefail

cd /home/user
bash redteam/hardening/run_confirm.sh
