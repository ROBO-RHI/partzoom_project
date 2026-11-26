#!/bin/bash
# Round 5, windows "eval1"/"eval2": closed-loop evals with --grasp_metrics 1 on test
# episodes 0-99 of insert peg and sort shape for the three round-5 models.
# Waits for the training queue (TRAINQ_DONE); jobs claimed atomically with mkdir.
cd ~/ishita_work/code && source partzoom/env.sh
export PYTHONDONTWRITEBYTECODE=1
W=$1
D=logs_partzoom/r5; LOG=$D/pipeline.log
mkdir -p $D/claims eval_logs/partzoom/r5
mark() { echo "$* $(date)" | tee -a $LOG; }
has() { grep -q "^$1 " $LOG 2>/dev/null; }
T=train_logs/partzoom_r5
I=insert_onto_square_peg
S=place_shape_in_shape_sorter
GZ="--token_mode part --zoom 1 --zoom_phase 1 --zoom_xattn 1"
ZX="--token_mode part --zoom 1 --zoom_xattn 1"
BL="--token_mode fps --region_source none"
JOBS=(
  "grasp_zoom_xattn|$S|$GZ"
  "zoom_xattn|$S|$ZX"
  "grasp_zoom_xattn|$I|$GZ"
  "zoom_xattn|$I|$ZX"
  "baseline_lr1e5_s1|$S|$BL"
  "baseline_lr1e5_s1|$I|$BL"
)
echo "worker $W waits for TRAINQ_DONE"; until has TRAINQ_DONE; do sleep 120; done
for job in "${JOBS[@]}"; do
  IFS='|' read -r NAME TK FLAGS <<< "$job"
  has "EVAL_DONE ${NAME}/${TK}" && continue
  has "TRAIN_DONE $NAME" || { mark EVAL_SKIP ${NAME}/${TK} no-checkpoint; continue; }
  mkdir $D/claims/${NAME}__${TK} 2>/dev/null || continue
  mark EVAL_START ${NAME}/${TK} worker$W
  xvfb-run -a -s "-screen 0 1024x768x24" python partzoom/eval_rollouts.py \
    --checkpoint $T/$NAME/last.pth --tasks $TK --episodes 0:100 --seed_dir data/partzoom/seeds/test \
    --output eval_logs/partzoom/r5/$NAME/$TK.jsonl --max_steps 12 --grasp_metrics 1 $FLAGS 2>&1 \
    | tee -a $D/eval_${NAME}_${TK}.log | grep --line-buffered -E "success=|Traceback|Error"
  N=$(wc -l < eval_logs/partzoom/r5/$NAME/$TK.jsonl 2>/dev/null || echo 0)
  if [ "$N" -ge 100 ]; then mark EVAL_DONE ${NAME}/${TK} worker$W; else mark EVAL_INCOMPLETE ${NAME}/${TK} n=$N worker$W; fi
done
mark EVALQ_DONE worker$W
echo "round-5 eval worker $W finished"
