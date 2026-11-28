#!/bin/bash
# Oracle in-hand compensation upper bound + grasp diagnostics (baseline_lr1e5, 100 test scenes).
# usage: comp.sh <task>   runs modes none, release, carry in sequence
cd ~/3d_diffuser_actor && source partzoom/env.sh
T=$1
for M in none release carry; do
  xvfb-run -a -s "-screen 0 1024x768x24" python partzoom/comp_eval.py \
    --checkpoint train_logs/partzoom/baseline_lr1e5/last.pth --task $T --mode $M \
    --ref eval_logs/comp/ref_$T.json --episodes 0:100 --out eval_logs/comp/${M}_$T.jsonl \
    2>&1 | grep --line-buffered -v Warning | tee -a logs_partzoom/comp_${M}_$T.log
  echo "COMP_DONE $M $T $(date)" >> logs_partzoom/pipeline.log
done
