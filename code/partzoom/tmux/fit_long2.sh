#!/bin/bash
# Learning curve of the DART fit test, part 2: continue fit_x4_s4000 to 6000 and 8000 steps (same settings as
# fit_long.sh). Step 6000: loss check + val probe; step 8000: full probe, then closed loop on 100 test scenes
# (insert peg success, the copy test 0/+-10 on insert peg, sort shape success).
# Waits for finish_abl.sh (dart8_p1) so it never shares the T4 with another job. usage: fit_long2.sh
source ~/3d_diffuser_actor/partzoom/tmux/common.sh
until has "ABL_ALL_DONE dart8_p1"; do sleep 60; done
PREV=fit_x4_s4000
for IT in 6000 8000; do
  NAME=fit_x4_s$IT
  if ! has "TRAIN_DONE $NAME"; then
    mark TRAIN_START $NAME
    partzoom/train_variant.sh $NAME $IT --token_mode fps --lr 1e-5 --tasks insert_onto_square_peg place_shape_in_shape_sorter \
      --batch_size 2 --dart_dir data/partzoom/dart8 --dart_p 1.0 --dart_extra 4 --checkpoint train_logs/partzoom/$PREV/last.pth
    [ -f train_logs/partzoom/$NAME/last.pth ] || { echo "training failed"; exec bash; }
    mark TRAIN_DONE $NAME
  fi
  if ! has "PROBE_DONE $NAME"; then
    if [ $IT = 8000 ]; then
      python partzoom/dart_probe.py --checkpoint train_logs/partzoom/$NAME/last.pth --dart_dir data/partzoom/dart8 --split train \
        --seeds 1 --limit 20 --out eval_logs/dart_probe/quick/${NAME}_train.json 2>&1 | tee logs_partzoom/probe_${NAME}_train.log | grep follow
    fi
    python partzoom/dart_probe.py --checkpoint train_logs/partzoom/$NAME/last.pth --dart_dir data/partzoom/dart_val --split val \
      --seeds 1 --out eval_logs/dart_probe/quick/${NAME}_val.json 2>&1 | tee logs_partzoom/probe_${NAME}_val.log | grep follow
    python partzoom/dart_losscheck.py train_logs/partzoom/$NAME/last.pth data/partzoom/dart8 10 2>&1 | grep "mean loss" | tee logs_partzoom/losscheck_$NAME.log
    mark PROBE_DONE $NAME
  fi
  PREV=$NAME
done
NAME=fit_x4_s8000
ev() {  # full closed-loop episodes, same protocol as abl.sh / finish_abl.sh
  local TK=$1 f=eval_logs/partzoom/$NAME/$1.jsonl
  mkdir -p eval_logs/partzoom/$NAME
  if ! [ -f $f ] || [ $(wc -l < $f) -lt 100 ]; then
    xvfb-run -a -s "-screen 0 1024x768x24" python partzoom/eval_rollouts.py --checkpoint train_logs/partzoom/$NAME/last.pth \
      --tasks $TK --episodes 0:100 --seed_dir data/partzoom/seeds/test --output $f \
      --max_steps 12 --token_mode fps --region_source none 2>&1 | tee -a logs_partzoom/eval_${NAME}_${TK}.log \
      | grep --line-buffered -E "success=|Traceback|Error"
  fi
  mark FIT_EVAL_DONE $NAME $TK
}
ev insert_onto_square_peg
partzoom/tmux/copy_b.sh insert_onto_square_peg $NAME "0|2 10|2 -10|2"
ev place_shape_in_shape_sorter
mark FIT_LONG2_DONE
exec bash
