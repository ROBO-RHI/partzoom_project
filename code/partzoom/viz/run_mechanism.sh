#!/bin/bash
# Render the mechanism videos (policy as trained vs pre-grasp yaw aligned, same scene) for the deck/README.
cd ~/3d_diffuser_actor && source partzoom/env.sh
r() { xvfb-run -a -s "-screen 0 1024x768x24" python partzoom/viz/mechanism_video.py --task "$@" 2>&1 \
      | grep --line-buffered -E "ep[0-9]+:|Traceback|Error"; }
r insert_onto_square_peg --episodes 1 9 81 87
r place_shape_in_shape_sorter --episodes 11 95
echo "MECHANISM VIDEOS DONE" | tee -a logs_partzoom/pipeline.log; exec bash
