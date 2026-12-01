#!/bin/bash
# Learning curve of the DART fit test: continue fit_x4 (lr 1e-5, insert peg + sort shape, batch 2, p = 1, 4 extra
# DART frames) from step 1000 (its last saved checkpoint) to 2000 and to 4000; probe + loss check after each segment.
source ~/3d_diffuser_actor/partzoom/tmux/common.sh
# (no memory cap: training peaks above 11 GB, so evals run after it)
PREV=fit_x4
for IT in 2000 4000; do
  NAME=fit_x4_s$IT
  if ! has "TRAIN_DONE $NAME"; then
    mark TRAIN_START $NAME
    partzoom/train_variant.sh $NAME $IT --token_mode fps --lr 1e-5 --tasks insert_onto_square_peg place_shape_in_shape_sorter \
      --batch_size 2 --dart_dir data/partzoom/dart8 --dart_p 1.0 --dart_extra 4 --checkpoint train_logs/partzoom/$PREV/last.pth
    [ -f train_logs/partzoom/$NAME/last.pth ] || { echo "training failed"; exec bash; }
    mark TRAIN_DONE $NAME
  fi
  python partzoom/dart_probe.py --checkpoint train_logs/partzoom/$NAME/last.pth --dart_dir data/partzoom/dart8 --split train \
    --seeds 1 --limit 20 --out eval_logs/dart_probe/quick/${NAME}_train.json 2>&1 | tee logs_partzoom/probe_${NAME}_train.log | grep follow
  python partzoom/dart_probe.py --checkpoint train_logs/partzoom/$NAME/last.pth --dart_dir data/partzoom/dart_val --split val \
    --seeds 1 --out eval_logs/dart_probe/quick/${NAME}_val.json 2>&1 | tee logs_partzoom/probe_${NAME}_val.log | grep follow
  python partzoom/dart_losscheck.py train_logs/partzoom/$NAME/last.pth data/partzoom/dart8 10 2>&1 | grep "mean loss" | tee logs_partzoom/losscheck_$NAME.log
  mark PROBE_DONE $NAME
  PREV=$NAME
done
exec bash
