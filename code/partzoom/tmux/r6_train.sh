#!/bin/bash
# Round 6b ("de-copying"), window "train". Waits for the perturbed-hover renders (decopy_render.sh),
# then:
#   1. copy-slope eval (decopy_eval.py) of baseline_lr1e5 (Harsh's, read-only) and baseline_lr1e5_s1,
#      before any training -> COPY_DONE;
#   2. trains decopy_lr1e5 (seed 0) and decopy_lr1e5_s1 (seed 1) with baseline_lr1e5's exact recipe
#      (train_variant.sh, lr 1e-5, 4000 it, batch 4, FPS tokens, same data, from the released
#      checkpoint) plus --extra_dataset data/partzoom_decopy/train --extra_prob 0.25;
#   3. after each: offline val (offline_eval.py, with the kf0 approach rows) and the copy-slope eval.
# Everything is written under ~/ishita_work/code; Harsh's checkpoints are only read.
cd ~/ishita_work/code && source partzoom/env.sh
export PYTHONDONTWRITEBYTECODE=1
D=logs_partzoom/r6; LOG=$D/pipeline.log; mkdir -p $D
OUT=eval_logs/partzoom/r6; mkdir -p $OUT/offline $OUT/perturbed
BASE=$HOME/ishita_work/code/train_logs; EXP=partzoom_r6
REF=$HOME/3d_diffuser_actor/train_logs/partzoom   # read-only
R5=$HOME/ishita_work/code/train_logs/partzoom_r5
mark() { echo "$* $(date)" | tee -a $LOG; }
has() { grep -q "^$1 " $LOG 2>/dev/null; }
wait_gpu() {  # wait while any GPU process runs from outside ~/ishita_work (e.g. Harsh's jobs)
  while true; do
    foreign=""
    for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
      cwd=$(readlink /proc/$pid/cwd 2>/dev/null)
      case "$cwd" in $HOME/ishita_work*) ;; *) foreign="$foreign $pid($cwd)";; esac
    done
    [ -z "$foreign" ] && return
    mark GPU_BUSY_WAIT$foreign; sleep 300
  done
}
copy_eval() {  # NAME CKPT
  has "COPYEVAL_DONE $1" && return
  wait_gpu; mark COPYEVAL_START $1
  python partzoom/decopy_eval.py --checkpoint $2 --output $OUT/perturbed/$1.json \
    --token_mode fps --region_source part > $D/copyeval_$1.log 2>&1 \
    && mark COPYEVAL_DONE $1 || mark COPYEVAL_FAILED $1
}
offline() {  # NAME CKPT
  has "OFFLINE_DONE $1" && return
  wait_gpu; mark OFFLINE_START $1
  python partzoom/offline_eval.py --checkpoint $2 \
    --tasks insert_onto_square_peg place_shape_in_shape_sorter slide_block_to_color_target \
    --seeds 2 --output $OUT/offline/$1.json --token_mode fps --region_source part > $D/offline_$1.log 2>&1 \
    && mark OFFLINE_DONE $1 || mark OFFLINE_FAILED $1
}
echo "waiting for the renders"
until has "RENDER_DONE train0" && has "RENDER_DONE train50" && has "RENDER_DONE val"; do sleep 60; done
copy_eval baseline_lr1e5 $REF/baseline_lr1e5/last.pth
copy_eval baseline_lr1e5_s1 $R5/baseline_lr1e5_s1/last.pth
mark COPY_DONE
# training waits for the probe-guided closed loop (pg_eval.sh, 2 workers) to keep the T4 to <= 2 jobs
until [ "$(grep -c '^PGQ_WORKER_DONE ' $LOG)" -ge 2 ]; do sleep 60; done
for m in "decopy_lr1e5|--seed 0" "decopy_lr1e5_s1|--seed 1"; do
  IFS='|' read -r NAME SEED <<< "$m"
  if ! has "TRAIN_DONE $NAME"; then
    wait_gpu; mark TRAIN_START $NAME
    bash partzoom/train_variant.sh $NAME 4000 --lr 1e-5 --token_mode fps $SEED \
      --extra_dataset data/partzoom_decopy/train --extra_prob 0.25 \
      --base_log_dir $BASE --exp_log_dir $EXP
    mv logs_partzoom/train_$NAME.log $D/ 2>/dev/null
    if [ -f $BASE/$EXP/$NAME/last.pth ] && grep -q "step 3999" $D/train_$NAME.log; then
      mark TRAIN_DONE $NAME
    else mark TRAIN_FAILED $NAME; continue; fi
  fi
  offline $NAME $BASE/$EXP/$NAME/last.pth
  copy_eval $NAME $BASE/$EXP/$NAME/last.pth
done
mark TRAINQ_DONE
echo "round-6b training queue finished"
