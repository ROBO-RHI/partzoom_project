#!/bin/bash
# Yaw diagnostics: offline val (insert + sort, 2 seeds) with pre-grasp (approach) yaw, for the
# five lr-1e-5 models. Harsh's checkpoints are only read; outputs under code/eval_logs/partzoom/diag/.
cd ~/ishita_work/code && source partzoom/env.sh
export PYTHONDONTWRITEBYTECODE=1
OUT=eval_logs/partzoom/diag/offline; D=logs_partzoom/diag; mkdir -p $OUT $D
REF=$HOME/3d_diffuser_actor/train_logs/partzoom; R5=train_logs/partzoom_r5
run() { N=$1; C=$2; shift 2
  [ -f $OUT/$N.json ] && return
  python partzoom/offline_eval.py --checkpoint $C --tasks insert_onto_square_peg place_shape_in_shape_sorter \
    --seeds 2 --output $OUT/$N.json "$@" > $D/offline_$N.log 2>&1 && echo "OFFLINE_DONE $N $(date)" >> $D/pipeline.log \
    || echo "OFFLINE_FAILED $N $(date)" >> $D/pipeline.log; }
run baseline_lr1e5 $REF/baseline_lr1e5/last.pth --token_mode fps --region_source part
run baseline_lr1e5_s1 $R5/baseline_lr1e5_s1/last.pth --token_mode fps --region_source part
run both_lr1e5 $REF/both_lr1e5/last.pth --token_mode part --zoom 1
run zoom_xattn $R5/zoom_xattn/last.pth --token_mode part --zoom 1 --zoom_xattn 1
run grasp_zoom_xattn $R5/grasp_zoom_xattn/last.pth --token_mode part --zoom 1 --zoom_phase 1 --zoom_xattn 1
echo "OFFLINEQ_DONE $(date)" >> $D/pipeline.log
