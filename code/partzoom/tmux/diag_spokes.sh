#!/bin/bash
# Release diagnosis on all 100 test scenes (baseline_lr1e5): predicted release pose, and the object's real pose
# after the arm reaches it but before the gripper opens.
cd ~/3d_diffuser_actor && source partzoom/env.sh
for T in insert_onto_square_peg place_shape_in_shape_sorter; do
  xvfb-run -a -s "-screen 0 1024x768x24" python partzoom/diag_inhand.py \
    --checkpoint train_logs/partzoom/baseline_lr1e5/last.pth --task $T \
    --episodes 0:100 --max_steps 12 --out eval_logs/diag/release_baseline_lr1e5_$T.jsonl \
    2>&1 | grep -v Warning | tee logs_partzoom/diag_release_$T.log
done
echo "DIAG_RELEASE_DONE $(date)" >> logs_partzoom/pipeline.log
