#!/bin/bash
# Copying test B (closed loop): rotate the policy's pre-grasp by delta, see whether the grasp follows.
# usage: copy_b.sh <task> [model name, default baseline_lr1e5] [conditions, default "0|2 10|2 -10|2 align|12"]
# delta 0/+10/-10 stop after the grasp (max_steps 2); align (PRIVILEGED) = full episodes.
# Outputs: eval_logs/copy/pre_<delta>_<task>.jsonl for baseline_lr1e5, eval_logs/copy/<model>/... otherwise.
source ~/3d_diffuser_actor/partzoom/tmux/common.sh
T=$1; NAME=${2:-baseline_lr1e5}; CONDS=${3:-"0|2 10|2 -10|2 align|12"}
C=train_logs/partzoom/$NAME/last.pth; REF=eval_logs/comp/ref_$T.json
OUT=eval_logs/copy; [ "$NAME" != baseline_lr1e5 ] && OUT=eval_logs/copy/$NAME; mkdir -p $OUT
for spec in $CONDS; do
  IFS='|' read -r D MS <<< "$spec"
  xvfb-run -a python partzoom/comp_eval.py --checkpoint $C --task $T --mode none --ref $REF --episodes 0:100 \
    --max_steps $MS --pre_delta "$D" --out $OUT/pre_${D}_$T.jsonl 2>&1 \
    | grep --line-buffered -E "^ep|Error|Traceback" | tee -a logs_partzoom/copy_b_${NAME}_$T.log
  mark COPY_B_DONE $NAME $D $T
done
