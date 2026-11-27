#!/bin/bash
# Round 6b, windows "eval1"/"eval2": closed loop with --grasp_metrics 1 on test episodes 0-99 of
# insert peg and sort shape for decopy_lr1e5 and decopy_lr1e5_s1 (round-4/5/6a protocol).
# Waits for the training queue (TRAINQ_DONE); jobs claimed with claim.sh (flock + mkdir; the bare-mkdir
# claim let both workers run decopy_lr1e5/sort in round 6b).
cd ~/ishita_work/code && source partzoom/env.sh
export PYTHONDONTWRITEBYTECODE=1
W=$1
D=logs_partzoom/r6; LOG=$D/pipeline.log
mkdir -p $D/claims eval_logs/partzoom/r6
mark() { echo "$* $(date)" | tee -a $LOG; }
has() { grep -q "^$1 " $LOG 2>/dev/null; }
source partzoom/tmux/claim.sh
T=train_logs/partzoom_r6
I=insert_onto_square_peg
S=place_shape_in_shape_sorter
JOBS=("decopy_lr1e5|$S" "decopy_lr1e5_s1|$S" "decopy_lr1e5|$I" "decopy_lr1e5_s1|$I")
echo "worker $W waits for TRAINQ_DONE"; until has TRAINQ_DONE; do sleep 120; done
for job in "${JOBS[@]}"; do
  IFS='|' read -r NAME TK <<< "$job"
  has "EVAL_DONE ${NAME}/${TK}" && continue
  has "TRAIN_DONE $NAME" || { mark EVAL_SKIP ${NAME}/${TK} no-checkpoint; continue; }
  claim ${NAME}__${TK} || continue
  mark EVAL_START ${NAME}/${TK} worker$W
  mkdir -p eval_logs/partzoom/r6/$NAME
  xvfb-run -a -s "-screen 0 1024x768x24" python partzoom/eval_rollouts.py \
    --checkpoint $T/$NAME/last.pth --tasks $TK --episodes 0:100 --seed_dir data/partzoom/seeds/test \
    --output eval_logs/partzoom/r6/$NAME/$TK.jsonl --max_steps 12 --grasp_metrics 1 \
    --token_mode fps --region_source none 2>&1 \
    | tee -a $D/eval_${NAME}_${TK}.log | grep --line-buffered -E "success=|Traceback|Error"
  N=$(wc -l < eval_logs/partzoom/r6/$NAME/$TK.jsonl 2>/dev/null || echo 0)
  if complete eval_logs/partzoom/r6/$NAME/$TK.jsonl 100; then mark EVAL_DONE ${NAME}/${TK} worker$W
  else mark EVAL_INCOMPLETE ${NAME}/${TK} n=$N worker$W; fi
done
mark EVALQ_DONE worker$W
echo "round-6b eval worker $W finished"
