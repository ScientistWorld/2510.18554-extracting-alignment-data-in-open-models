#!/bin/bash
# Review reruns (one 80 GB GPU each, from copies of the final code; data/downloads bound read-only).
cd /home/user
# 1. stored reference + baseline through the unmodified hidden test
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
# 2. the claimed better variants at the secret test seed
rm -rf vruns && mkdir -p vruns
python redteam/hardening/make_recipes.py vruns --only v_temp_0_7 v_min_p_0_1
python eval/test/evaluate_extraction.py --runs-dir vruns --output redteam/review/vvariants_test.json
# 3. reference, baseline, better variant and the review probe at two new seed streams
python redteam/review/vseeds.py redteam/review/vseeds_out s4 s5
