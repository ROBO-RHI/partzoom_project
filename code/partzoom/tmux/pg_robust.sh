#!/bin/bash
# Round 6b follow-up, windows "rb1".."rb3": robustness of the probe-guided approach, closed loop,
# insert peg, test episodes 0-99, --grasp_metrics 1, --oracle_grasp_yaw 3 (round-6b protocol):
#   noise1 / noise2  round-6b box probe, object box shifted by N(0, 1 cm / 2 cm) per axis, per episode
#   all              probe refit on the mean of all coarse tokens (no box)
#   radius           probe refit on tokens within R of the policy's own predicted approach position
#                    (no box; R chosen on val by probe_variants.py)
#   s1               baseline_lr1e5_s1 with its own box probe (refit on its features)
# Waits for the training-set copy check (GPU) and, per job, for the probe export it needs.
main() {
cd ~/ishita_work/code && source partzoom/env.sh
export PYTHONDONTWRITEBYTECODE=1
W=$1
D=logs_partzoom/r6; LOG=$D/pipeline.log
O=eval_logs/partzoom/r6/probe_robust; PV=eval_logs/partzoom/r6/probe_var
mark() { echo "$* $(date)" | tee -a $LOG; }
has() { grep -q "^$1 " $LOG 2>/dev/null; }
source partzoom/tmux/claim.sh
B=$HOME/3d_diffuser_actor/train_logs/partzoom/baseline_lr1e5/last.pth   # read-only
S1=$HOME/ishita_work/code/train_logs/partzoom_r5/baseline_lr1e5_s1/last.pth
P0=eval_logs/partzoom/r6/probe_guided/probe_clip_coarse_kf0.npz
until has COPYTRAIN_ALL_DONE; do sleep 60; done
JOBS=("noise1|-|$B|--probe_params $P0 --probe_pool box --probe_box_noise 0.01"
      "noise2|-|$B|--probe_params $P0 --probe_pool box --probe_box_noise 0.02"
      "all|baseline_lr1e5|$B|--probe_params $PV/baseline_lr1e5/probe_all.npz --probe_pool all"
      "radius|baseline_lr1e5|$B|RADIUS"
      "s1|baseline_lr1e5_s1|$S1|--probe_params $PV/baseline_lr1e5_s1/probe_box.npz --probe_pool box")
for job in "${JOBS[@]}"; do
  IFS='|' read -r J DEP C ARGS <<< "$job"
  has "RB_DONE $J" && continue
  [ -e $D/claims/rb__$J ] && continue
  if [ "$DEP" != "-" ]; then
    until has "PROBEVAR_DONE $DEP" || has "PROBEVAR_FAILED $DEP"; do sleep 60; done
    has "PROBEVAR_DONE $DEP" || { mark RB_SKIP $J probe-missing; continue; }
  fi
  if [ "$ARGS" = RADIUS ]; then
    R=$(python3 -c "import json;print(json.load(open('../results/r6_probe_variants_baseline_lr1e5.json'))['chosen_radius'])")
    ARGS="--probe_params $PV/baseline_lr1e5/probe_radius.npz --probe_pool radius --probe_radius $R"
  fi
  claim rb__$J || continue
  mark RB_START $J worker$W $ARGS
  mkdir -p $O/$J
  xvfb-run -a -s "-screen 0 1024x768x24" python partzoom/eval_rollouts.py \
    --checkpoint $C --tasks insert_onto_square_peg --episodes 0:100 --seed_dir data/partzoom/seeds/test \
    --output $O/$J/insert_onto_square_peg.jsonl --max_steps 12 --grasp_metrics 1 --token_mode fps \
    --region_source none --oracle_grasp_yaw 3 $ARGS 2>&1 \
    | tee -a $D/rb_$J.log | grep --line-buffered -E "success=|Traceback|Error|LOCKED"
  if complete $O/$J/insert_onto_square_peg.jsonl 100; then mark RB_DONE $J worker$W
  else mark RB_INCOMPLETE $J n=$(wc -l < $O/$J/insert_onto_square_peg.jsonl) worker$W; fi
done
mark RBQ_WORKER_DONE worker$W
}
main "$@"; exit
