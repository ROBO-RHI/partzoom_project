#!/bin/bash
# Round 6b, windows "r1"/"r2": re-render insert-peg pre-grasp hovers with a yaw offset
# (perturb_hover.py). Worker 1: train episode files 0-49; worker 2: train 50-99, then val.
# Train: 8 stratified offsets in [-25, 25] deg + an unperturbed re-render; val: fixed grid.
# Outputs: data/partzoom_decopy/{train,val}/ (inside ~/ishita_work, not in git).
cd ~/ishita_work/code && source partzoom/env.sh
export PYTHONDONTWRITEBYTECODE=1
W=$1
mkdir -p logs_partzoom/r6
LOG=logs_partzoom/r6/pipeline.log
mark() { echo "$* $(date)" | tee -a $LOG; }
run() { xvfb-run -a -s "-screen 0 1024x768x24" python partzoom/perturb_hover.py --out data/partzoom_decopy "$@"; }
if [ "$W" = 1 ]; then
  mark RENDER_START train0
  run --split train --offsets strat:8:25+0 --start 0 --num 50 > logs_partzoom/r6/render_train0.log 2>&1
  mark RENDER_DONE train0 exit=$?
else
  mark RENDER_START train50
  run --split train --offsets strat:8:25+0 --start 50 --num 50 > logs_partzoom/r6/render_train50.log 2>&1
  mark RENDER_DONE train50 exit=$?
  mark RENDER_START val
  run --split val --offsets 0,5,-5,10,-10,15,-15,20,-20,25,-25 > logs_partzoom/r6/render_val.log 2>&1
  mark RENDER_DONE val exit=$?
fi
