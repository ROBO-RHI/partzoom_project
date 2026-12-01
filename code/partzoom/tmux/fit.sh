#!/bin/bash
# DART fit test: can the model learn to rotate back on DART views at all at lr 1e-5, given a heavy dose?
# fit_x4: insert peg + sort shape only, batch 2, frame 1 always swapped (p = 1) plus 4 extra DART frames per sample
# (about 55% of frames are DART frames). Run with ITERS 1500, but last.pth is only written every val_freq = 1000 steps,
# so the probed checkpoint is step 1000. Then probe on its training views and held-out val views.
# fit_rh: same, plus the rotation head (rotation_proj/_self_attn/_predictor) at lr 1e-4 (--new_param_lr 1e-4 --fast_keys rotation_).
source ~/3d_diffuser_actor/partzoom/tmux/common.sh
NAME=${1:-fit_x4}; ITERS=${2:-1500}; EXTRA=${3:-4}; shift 3; MORE="$@"
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
# (run one training at a time on the T4)
if ! has "TRAIN_DONE $NAME"; then
  mark TRAIN_START $NAME
  partzoom/train_variant.sh $NAME $ITERS --token_mode fps --lr 1e-5 --tasks insert_onto_square_peg place_shape_in_shape_sorter \
    --batch_size 2 --dart_dir data/partzoom/dart8 --dart_p 1.0 --dart_extra $EXTRA $MORE
  [ -f train_logs/partzoom/$NAME/last.pth ] || { echo "training failed"; exec bash; }
  mark TRAIN_DONE $NAME
fi
mkdir -p eval_logs/dart_probe/quick
python partzoom/dart_probe.py --checkpoint train_logs/partzoom/$NAME/last.pth --dart_dir data/partzoom/dart8 --split train \
  --seeds 1 --limit 20 --out eval_logs/dart_probe/quick/${NAME}_train.json 2>&1 | tee logs_partzoom/probe_${NAME}_train.log | grep follow
python partzoom/dart_probe.py --checkpoint train_logs/partzoom/$NAME/last.pth --dart_dir data/partzoom/dart_val --split val \
  --seeds 1 --out eval_logs/dart_probe/quick/${NAME}_val.json 2>&1 | tee logs_partzoom/probe_${NAME}_val.log | grep follow
python partzoom/dart_losscheck.py train_logs/partzoom/$NAME/last.pth data/partzoom/dart8 10 2>&1 | grep "mean loss" | tee logs_partzoom/losscheck_$NAME.log
mark PROBE_DONE $NAME
exec bash
