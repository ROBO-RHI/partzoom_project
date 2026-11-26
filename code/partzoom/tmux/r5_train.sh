#!/bin/bash
# Round 5, window "train": train the three models sequentially with baseline_lr1e5's
# recipe (lr 1e-5, 4000 it, batch 4, same data), each followed by its offline val eval
# (with predicted-grasp yaw); then offline val of the two lr-1e-5 reference models.
# Everything is written under ~/ishita_work/code; Harsh's checkpoints are only read.
cd ~/ishita_work/code && source partzoom/env.sh
export PYTHONDONTWRITEBYTECODE=1
D=logs_partzoom/r5; LOG=$D/pipeline.log; mkdir -p $D
OUT=eval_logs/partzoom/r5/offline; mkdir -p $OUT
BASE=$HOME/ishita_work/code/train_logs; EXP=partzoom_r5
REF=$HOME/3d_diffuser_actor/train_logs/partzoom   # read-only
mark() { echo "$* $(date)" | tee -a $LOG; }
has() { grep -q "^$1 " $LOG 2>/dev/null; }
# wait while any GPU process runs from outside ~/ishita_work (e.g. Harsh's jobs)
wait_gpu() {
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
offline() {  # NAME CKPT FLAGS...
  local N=$1 C=$2; shift 2
  has "OFFLINE_DONE $N" && return
  wait_gpu; mark OFFLINE_START $N
  python partzoom/offline_eval.py --checkpoint $C \
    --tasks insert_onto_square_peg place_shape_in_shape_sorter slide_block_to_color_target \
    --seeds 2 --output $OUT/$N.json "$@" > $D/offline_$N.log 2>&1 \
    && mark OFFLINE_DONE $N || mark OFFLINE_FAILED $N
}
MODELS=(
  "grasp_zoom_xattn|--token_mode part --zoom 1 --zoom_phase 1 --zoom_xattn 1"
  "zoom_xattn|--token_mode part --zoom 1 --zoom_xattn 1"
  "baseline_lr1e5_s1|--token_mode fps --seed 1"
)
for m in "${MODELS[@]}"; do
  IFS='|' read -r NAME FLAGS <<< "$m"
  if ! has "TRAIN_DONE $NAME"; then
    wait_gpu; mark TRAIN_START $NAME
    # train_variant.sh = Harsh's exact command (lr 1e-4 overridden by --lr 1e-5, as for baseline_lr1e5)
    bash partzoom/train_variant.sh $NAME 4000 --lr 1e-5 $FLAGS \
      --base_log_dir $BASE --exp_log_dir $EXP
    mv logs_partzoom/train_$NAME.log $D/ 2>/dev/null
    if [ -f $BASE/$EXP/$NAME/last.pth ] && grep -q "step 3999" $D/train_$NAME.log; then
      mark TRAIN_DONE $NAME
    else mark TRAIN_FAILED $NAME; continue; fi
  fi
  OFLAGS=$(echo "$FLAGS" | sed 's/--seed [0-9]*//')
  [ "$NAME" = baseline_lr1e5_s1 ] && OFLAGS="--token_mode fps --region_source part"
  offline $NAME $BASE/$EXP/$NAME/last.pth $OFLAGS
done
offline ref_baseline_lr1e5 $REF/baseline_lr1e5/last.pth --token_mode fps --region_source part
offline ref_both_lr1e5 $REF/both_lr1e5/last.pth --token_mode part --zoom 1
mark TRAINQ_DONE
echo "round-5 training queue finished"
