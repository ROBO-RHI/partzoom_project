#!/bin/bash
# DART fine-tune, window "dart2": after training, offline per-keyframe errors and the copying test (+-10 deg).
source ~/3d_diffuser_actor/partzoom/tmux/common.sh
until has "TRAIN_DONE dart_lr1e5"; do sleep 60; done
[ -f eval_logs/offline_sym/dart_lr1e5.json ] || python partzoom/offline_eval.py \
  --checkpoint train_logs/partzoom/dart_lr1e5/last.pth --tasks $TASKS --output eval_logs/offline_sym/dart_lr1e5.json \
  --token_mode fps --region_source none 2>&1 | grep --line-buffered -E "pos |Traceback|Error"
mark DART_OFFLINE_DONE
for TK in insert_onto_square_peg place_shape_in_shape_sorter; do
  partzoom/tmux/copy_b.sh $TK dart_lr1e5 "0|2 10|2 -10|2"
done
mark DART_COPY_DONE
exec bash
