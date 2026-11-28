#!/bin/bash
# Render candidate rollout videos (baseline_lr1e5 vs both_lr1e5) for all three tasks.
cd ~/3d_diffuser_actor && source partzoom/env.sh
OUT=$HOME/harsh/partzoom_project/figs/visuals/candidates
mkdir -p $OUT
run() { xvfb-run -a -s "-screen 0 1024x768x24" python partzoom/viz/rollout_video.py --out $OUT --task "$@" 2>&1 \
        | grep --line-buffered -E "ep[0-9]+:|Traceback|Error"; }
run insert_onto_square_peg --episodes 8 19 21 2 11 3 4
run place_shape_in_shape_sorter --episodes 27 29 31 0 1 11
run slide_block_to_color_target --episodes 45 46 0 1 4
echo "ALL VIDEOS DONE"; exec bash
