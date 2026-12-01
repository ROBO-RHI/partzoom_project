#!/bin/bash
# Sort replication of (f): a fresh same-session pair (session 5), control + (f) = (d) + contact search with the refit
# approach probes, test 0-99, --grasp_metrics. Same arguments as session 4 (rc_f2.sh).
cd ~/work/from_harsh/ishita_work/code && source partzoom/env.sh
export PYTHONDONTWRITEBYTECODE=1
D=logs_partzoom/read_comp; LOG=$D/pipeline.log; R=eval_logs/partzoom/read_comp; E=$R/session5; mkdir -p $E
P0=$R/probes/baseline_lr1e5; P1=$R/probes/refit; T=place_shape_in_shape_sorter
mark() { echo "$* $(date)" | tee -a $LOG; }
run() {  # NAME ARGS...
  local N=$1; shift; mkdir -p $E/$N; mark EVAL_START session5/$N/$T
  xvfb-run -a -s "-screen 0 1024x768x24" python partzoom/eval_rollouts.py --checkpoint train_logs/partzoom/baseline_lr1e5/last.pth \
    --tasks $T --episodes 0:100 --seed_dir data/partzoom/seeds/test --output $E/$N/$T.jsonl --max_steps 12 \
    --grasp_metrics 1 --token_mode fps --region_source none "$@" > $D/eval_s5_$N.log 2>&1
  n=$(wc -l < $E/$N/$T.jsonl 2>/dev/null || echo 0)
  [ "$n" -eq 100 ] && mark EVAL_DONE session5/$N/$T n=$n || mark EVAL_FAILED session5/$N/$T n=$n
}
run control --release_log 1 &
sleep 60
run refit_search --oracle_grasp_yaw 3 --probe_params $P1/approach_probe.npz --probe_pool box --approach_nearest current \
  --release_comp 1 --inhand_params $P0/inhand_probe.npz --approach_objects cube triangular_prism \
  --comp_objects triangular_prism --search_objects cube triangular_prism &
wait
mark REP_ALL_DONE
