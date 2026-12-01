#!/bin/bash
# Round 7 (canonical grasp labels), window "train":
#   1. trains baseline_canon (seed 0) and baseline_canon_s1 (seed 1) with baseline_lr1e5's exact recipe
#      (train_variant.sh, lr 1e-5, 4000 it, batch 4, FPS tokens, from the released checkpoint) on the
#      relabelled data data/partzoom/packaged_canon (canon_relabel.py);
#   2. offline val on the ORIGINAL val labels for the two canon models and both baseline_lr1e5 seeds;
#   3. waits for the closed-loop workers (r7_eval.sh) and writes results/r7_canon.md (canon_report.py).
cd ~/work/from_harsh/ishita_work/code && source partzoom/env.sh
export PYTHONDONTWRITEBYTECODE=1
D=logs_partzoom/r7; LOG=$D/pipeline.log; mkdir -p $D
OUT=eval_logs/partzoom/r7; mkdir -p $OUT/offline
BASE=train_logs; EXP=partzoom_r7
mark() { echo "$* $(date)" | tee -a $LOG; }
has() { grep -q "^$1 " $LOG 2>/dev/null; }
offline() {  # NAME CKPT
  has "OFFLINE_DONE $1" && return
  mark OFFLINE_START $1
  python partzoom/offline_eval.py --checkpoint $2 \
    --tasks insert_onto_square_peg place_shape_in_shape_sorter \
    --valset data/partzoom/packaged/val --seeds 2 --output $OUT/offline/$1.json \
    --token_mode fps --region_source part > $D/offline_$1.log 2>&1 \
    && mark OFFLINE_DONE $1 || mark OFFLINE_FAILED $1
}
for m in "baseline_canon|0" "baseline_canon_s1|1"; do
  IFS='|' read -r NAME SEED <<< "$m"
  has "TRAIN_DONE $NAME" && continue
  mark TRAIN_START $NAME
  bash partzoom/train_variant.sh $NAME 4000 --lr 1e-5 --token_mode fps --seed $SEED \
    --dataset data/partzoom/packaged_canon/train --valset data/partzoom/packaged_canon/val \
    --base_log_dir $BASE --exp_log_dir $EXP
  mv logs_partzoom/train_$NAME.log $D/ 2>/dev/null
  if [ -f $BASE/$EXP/$NAME/last.pth ] && grep -q "step 3999" $D/train_$NAME.log; then
    mark TRAIN_DONE $NAME
  else mark TRAIN_FAILED $NAME; fi
done
offline baseline_canon $BASE/$EXP/baseline_canon/last.pth
offline baseline_canon_s1 $BASE/$EXP/baseline_canon_s1/last.pth
offline baseline_lr1e5 train_logs/partzoom/baseline_lr1e5/last.pth
offline baseline_lr1e5_s1 train_logs/partzoom_r5/baseline_lr1e5_s1/last.pth
mark OFFLINE_ALL
until [ "$(grep -c '^EVAL_DONE \|^EVAL_FAILED ' $LOG)" -ge 8 ]; do sleep 120; done
python partzoom/canon_report.py > $D/report.log 2>&1 && mark REPORT_DONE || mark REPORT_FAILED
mark ALL_DONE
