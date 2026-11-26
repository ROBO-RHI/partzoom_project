#!/bin/bash
# Yaw diagnostics, windows "w1"/"w2": baseline_lr1e5 (Harsh's checkpoint, read-only) on test
# episodes 0-99 of insert peg and sort shape with --grasp_metrics 1, in three conditions:
#   oracle_grasp    --oracle_grasp_yaw 1  (yaw replaced at the closing keypose)
#   oracle_pregrasp --oracle_grasp_yaw 2  (yaw replaced at open keyposes before the first grasp)
#   control         no oracle (same-session rerun, for run-to-run noise)
# Jobs are claimed atomically with mkdir; outputs go to code/eval_logs/partzoom/diag/.
cd ~/ishita_work/code && source partzoom/env.sh
export PYTHONDONTWRITEBYTECODE=1
W=$1
D=logs_partzoom/diag; LOG=$D/pipeline.log
mkdir -p $D/claims eval_logs/partzoom/diag
mark() { echo "$* $(date)" | tee -a $LOG; }
has() { grep -q "^$1 " $LOG 2>/dev/null; }
C=$HOME/3d_diffuser_actor/train_logs/partzoom/baseline_lr1e5/last.pth
I=insert_onto_square_peg
S=place_shape_in_shape_sorter
JOBS=(
  "oracle_grasp|$S|--oracle_grasp_yaw 1"
  "oracle_pregrasp|$S|--oracle_grasp_yaw 2"
  "control|$S|"
  "oracle_grasp|$I|--oracle_grasp_yaw 1"
  "oracle_pregrasp|$I|--oracle_grasp_yaw 2"
  "control|$I|"
)
for job in "${JOBS[@]}"; do
  IFS='|' read -r NAME TK FLAGS <<< "$job"
  has "EVAL_DONE ${NAME}/${TK}" && continue
  mkdir $D/claims/${NAME}__${TK} 2>/dev/null || continue
  mark EVAL_START ${NAME}/${TK} worker$W
  mkdir -p eval_logs/partzoom/diag/$NAME
  xvfb-run -a -s "-screen 0 1024x768x24" python partzoom/eval_rollouts.py \
    --checkpoint $C --tasks $TK --episodes 0:100 --seed_dir data/partzoom/seeds/test \
    --output eval_logs/partzoom/diag/$NAME/$TK.jsonl --max_steps 12 --grasp_metrics 1 \
    --token_mode fps --region_source none $FLAGS 2>&1 \
    | tee -a $D/eval_${NAME}_${TK}.log | grep --line-buffered -E "success=|Traceback|Error"
  N=$(wc -l < eval_logs/partzoom/diag/$NAME/$TK.jsonl 2>/dev/null || echo 0)
  if [ "$N" -ge 100 ]; then mark EVAL_DONE ${NAME}/${TK} worker$W; else mark EVAL_INCOMPLETE ${NAME}/${TK} n=$N worker$W; fi
done
mark EVALQ_DONE worker$W
echo "diag eval worker $W finished"
