#!/bin/bash
# Copying test B (closed loop): rotate the policy's pre-grasp by delta, see whether the grasp follows.
# usage: copy_b.sh <task>.  delta 0/+10/-10 stop after the grasp (max_steps 2); align (PRIVILEGED) = full episodes.
source ~/3d_diffuser_actor/partzoom/tmux/common.sh
T=$1; C=train_logs/partzoom/baseline_lr1e5/last.pth; REF=eval_logs/comp/ref_$T.json
for spec in "0|2" "10|2" "-10|2" "align|12"; do
  IFS='|' read -r D MS <<< "$spec"
  xvfb-run -a python partzoom/comp_eval.py --checkpoint $C --task $T --mode none --ref $REF --episodes 0:100 \
    --max_steps $MS --pre_delta "$D" --out eval_logs/copy/pre_${D}_$T.jsonl 2>&1 \
    | grep --line-buffered -E "^ep|Error|Traceback" | tee -a logs_partzoom/copy_b_$T.log
  mark COPY_B_DONE $D $T
done
exec bash
