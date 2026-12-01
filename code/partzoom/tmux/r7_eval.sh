#!/bin/bash
# Round 7 closed loop, worker $1: 100 insert + 100 sort test scenes (episodes 0-99) with --grasp_metrics,
# max 12 steps, same flags as round 6a's control. Controls: baseline_lr1e5 (Harsh's) and baseline_lr1e5_s1,
# in this session; canon models once trained. Worker 2 starts only after both trainings, to leave the
# 4 CPUs to training. Jobs are claimed with mkdir, so the two workers never run the same job.
cd ~/work/from_harsh/ishita_work/code && source partzoom/env.sh
export PYTHONDONTWRITEBYTECODE=1
W=$1; D=logs_partzoom/r7; LOG=$D/pipeline.log; C=$D/claims; mkdir -p $C
OUT=eval_logs/partzoom/r7
mark() { echo "$* $(date)" | tee -a $LOG; }
has() { grep -q "^$1 " $LOG 2>/dev/null; }
ckpt() { case $1 in
  baseline_lr1e5) echo train_logs/partzoom/baseline_lr1e5/last.pth;;
  baseline_lr1e5_s1) echo train_logs/partzoom_r5/baseline_lr1e5_s1/last.pth;;
  *) echo train_logs/partzoom_r7/$1/last.pth;; esac; }
[ "$W" = 2 ] && until has "TRAIN_DONE baseline_canon_s1" || has "TRAIN_FAILED baseline_canon_s1"; do sleep 120; done
for job in baseline_lr1e5/insert_onto_square_peg baseline_lr1e5/place_shape_in_shape_sorter \
           baseline_lr1e5_s1/insert_onto_square_peg baseline_lr1e5_s1/place_shape_in_shape_sorter \
           baseline_canon/insert_onto_square_peg baseline_canon/place_shape_in_shape_sorter \
           baseline_canon_s1/insert_onto_square_peg baseline_canon_s1/place_shape_in_shape_sorter; do
  M=${job%/*}; T=${job#*/}
  case $M in baseline_canon*) until has "TRAIN_DONE $M" || has "TRAIN_FAILED $M"; do sleep 120; done
    has "TRAIN_FAILED $M" && { mkdir $C/${M}_$T 2>/dev/null && mark EVAL_FAILED $job notrained; continue; };; esac
  mkdir $C/${M}_$T 2>/dev/null || continue
  mkdir -p $OUT/$M; mark EVAL_START $job worker$W
  xvfb-run -a -s "-screen 0 1024x768x24" python partzoom/eval_rollouts.py \
    --checkpoint $(ckpt $M) --tasks $T --episodes 0:100 --seed_dir data/partzoom/seeds/test \
    --output $OUT/$M/$T.jsonl --max_steps 12 --grasp_metrics 1 \
    --token_mode fps --region_source none > $D/eval_${M}_$T.log 2>&1
  n=$(wc -l < $OUT/$M/$T.jsonl 2>/dev/null || echo 0)
  [ "$n" -eq 100 ] && mark EVAL_DONE $job n=$n || mark EVAL_FAILED $job n=$n
done
mark WORKER_DONE $W
