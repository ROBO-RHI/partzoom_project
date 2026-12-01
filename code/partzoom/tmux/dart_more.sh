#!/bin/bash
# Ablation data: 6 more DART alternatives per training demo (seed 2), for the stronger-dose DART runs.
source ~/3d_diffuser_actor/partzoom/tmux/common.sh
for TK in insert_onto_square_peg place_shape_in_shape_sorter; do
  has "DART_MORE_DONE $TK" && continue
  xvfb-run -a python partzoom/dart_gen.py --task $TK --k 6 --seed 2 --out data/partzoom/dart_more 2>&1 \
    | tee logs_partzoom/dart_more_$TK.log | grep --line-buffered -E "^DONE|Error|Traceback"
  grep -q "^DONE" logs_partzoom/dart_more_$TK.log && mark DART_MORE_DONE $TK
done
exec bash
