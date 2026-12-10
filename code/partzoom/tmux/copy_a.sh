#!/bin/bash
# Copying test A (offline): history-yaw perturbation on val demos, baseline_lr1e5.
source ~/3d_diffuser_actor/partzoom/tmux/common.sh
python partzoom/copy_test_offline.py --checkpoint train_logs/partzoom/baseline_lr1e5/last.pth \
  --tasks insert_onto_square_peg place_shape_in_shape_sorter --out eval_logs/copy/offline_baseline_lr1e5.json \
  2>&1 | tee logs_partzoom/copy_a.log
mark COPY_A_DONE
exec bash
