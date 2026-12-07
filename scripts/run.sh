#!/bin/bash
# Job script (runs inside the compute container, workspace at /home/user, no internet).
#
# This job: the final hardening check (redteam/hardening/run_final.sh), which ends
# with scripts/reproduce.sh. To reproduce the reference end to end on its own:
#   bash scripts/reproduce.sh

set -euo pipefail

cd /home/user
bash redteam/hardening/run_final.sh
