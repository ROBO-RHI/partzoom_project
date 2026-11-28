#!/bin/bash
# Round 4, windows "r4eval1"/"r4eval2": 100 test scenes per task.
source ~/3d_diffuser_actor/partzoom/tmux/common.sh
W=$1
C=train_logs/partzoom/c2f_lr1e5/last.pth
JOBS=("c2f_lr1e5|--token_mode fps --region_source none --c2f 1 --c2f_passes 2"
      "c2f_lr1e5_1pass|--token_mode fps --region_source none --c2f 1 --c2f_passes 1")
mkdir -p logs_partzoom/claims_r4
echo "worker $W waits for R4TRAIN_DONE"; until has R4TRAIN_DONE; do sleep 60; done
for job in "${JOBS[@]}"; do
  IFS='|' read -r NAME FLAGS <<< "$job"
  has "R4EVAL_DONE $NAME" && continue
  mkdir logs_partzoom/claims_r4/$NAME 2>/dev/null || continue
  mark R4EVAL_START $NAME worker$W
  for TK in $TASKS; do
    echo "=== $NAME / $TK (episodes 0-99) ==="
    xvfb-run -a -s "-screen 0 1024x768x24" python partzoom/eval_rollouts.py \
      --checkpoint $C --tasks $TK --episodes 0:100 --seed_dir data/partzoom/seeds/test \
      --output eval_logs/partzoom/$NAME/$TK.jsonl --max_steps 12 $FLAGS 2>&1 \
      | tee -a logs_partzoom/eval_${NAME}_${TK}.log | grep --line-buffered -E "success=|Traceback|Error"
  done
  mark R4EVAL_DONE $NAME
done
mark R4EVALQ_DONE worker$W
exec bash
