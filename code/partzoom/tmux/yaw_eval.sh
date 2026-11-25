#!/bin/bash
# Grasp-yaw round: closed-loop evals with --grasp_metrics 1 on test episodes 0-99
# of insert peg and sort shape, for 4 models. Run one worker per tmux window:
#   bash partzoom/tmux/yaw_eval.sh 1      (and 2 in a second window)
# Jobs are (model, task) pairs claimed atomically with mkdir, longest first.
# Everything is written under ~/ishita_work/code (eval_logs/partzoom/yaw, logs_partzoom/yaw).
cd ~/ishita_work/code && source partzoom/env.sh
export PYTHONDONTWRITEBYTECODE=1
W=$1
D=logs_partzoom/yaw
LOG=$D/pipeline.log
mkdir -p $D/claims eval_logs/partzoom/yaw
mark() { echo "$* $(date)" | tee -a $LOG; }
has() { grep -q "^$1 " $LOG 2>/dev/null; }

REL=train_logs/diffuser_actor_peract.pth
T=$HOME/3d_diffuser_actor/train_logs/partzoom     # read-only
FPS="--token_mode fps --region_source none"
BOTH="--token_mode part --zoom 1"
OBJ="--zoom 1 --region_source object"
I=insert_onto_square_peg
S=place_shape_in_shape_sorter
# NAME|CKPT|TASK|FLAGS, ordered by expected duration (longest first)
JOBS=(
  "released|$REL|$I|$FPS"
  "zoom_object|$T/zoom_object/last.pth|$S|$OBJ"
  "both_lr1e5|$T/both_lr1e5/last.pth|$S|$BOTH"
  "released|$REL|$S|$FPS"
  "baseline_lr1e5|$T/baseline_lr1e5/last.pth|$S|$FPS"
  "both_lr1e5|$T/both_lr1e5/last.pth|$I|$BOTH"
  "zoom_object|$T/zoom_object/last.pth|$I|$OBJ"
  "baseline_lr1e5|$T/baseline_lr1e5/last.pth|$I|$FPS"
)
for job in "${JOBS[@]}"; do
  IFS='|' read -r NAME CKPT TK FLAGS <<< "$job"
  has "DONE ${NAME}/${TK}" && continue
  mkdir $D/claims/${NAME}__${TK} 2>/dev/null || continue
  mark START ${NAME}/${TK} worker$W
  xvfb-run -a -s "-screen 0 1024x768x24" python partzoom/eval_rollouts.py \
    --checkpoint $CKPT --tasks $TK --episodes 0:100 --seed_dir data/partzoom/seeds/test \
    --output eval_logs/partzoom/yaw/$NAME/$TK.jsonl --max_steps 12 --grasp_metrics 1 $FLAGS 2>&1 \
    | tee -a $D/eval_${NAME}_${TK}.log | grep --line-buffered -E "success=|Traceback|Error"
  N=$(wc -l < eval_logs/partzoom/yaw/$NAME/$TK.jsonl 2>/dev/null || echo 0)
  if [ "$N" -ge 100 ]; then mark DONE ${NAME}/${TK} worker$W; else mark INCOMPLETE ${NAME}/${TK} n=$N worker$W; fi
done
mark QUEUE_DONE worker$W
echo "yaw eval worker $W finished"
