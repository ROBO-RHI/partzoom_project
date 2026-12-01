#!/bin/bash
# Read & Compensate variant (d), shape-aware, sort only, test 0-99, with a same-session control (2 workers):
#   star, moon: no corrections; cube: approach probe only; prism: approach probe + in-hand compensation (as b).
# Then rc_report_d.py -> results/read_compensate/shape_aware.md and a local commit as ishita.
cd ~/work/from_harsh/ishita_work/code && source partzoom/env.sh
export PYTHONDONTWRITEBYTECODE=1
D=logs_partzoom/read_comp; LOG=$D/pipeline.log; E=eval_logs/partzoom/read_comp/session2; mkdir -p $E
P=eval_logs/partzoom/read_comp/probes/baseline_lr1e5; T=place_shape_in_shape_sorter
mark() { echo "$* $(date)" | tee -a $LOG; }
run() {  # NAME ARGS...
  local N=$1; shift; mkdir -p $E/$N; mark EVAL_START session2/$N/$T
  xvfb-run -a -s "-screen 0 1024x768x24" python partzoom/eval_rollouts.py --checkpoint train_logs/partzoom/baseline_lr1e5/last.pth \
    --tasks $T --episodes 0:100 --seed_dir data/partzoom/seeds/test --output $E/$N/$T.jsonl --max_steps 12 \
    --grasp_metrics 1 --token_mode fps --region_source none "$@" > $D/eval_s2_$N.log 2>&1
  n=$(wc -l < $E/$N/$T.jsonl 2>/dev/null || echo 0)
  [ "$n" -eq 100 ] && mark EVAL_DONE session2/$N/$T n=$n || mark EVAL_FAILED session2/$N/$T n=$n
}
run control --release_log 1 &
sleep 60
run shape_aware --oracle_grasp_yaw 3 --probe_params $P/approach_probe.npz --probe_pool box --approach_nearest current \
  --release_comp 1 --inhand_params $P/inhand_probe.npz --approach_objects cube triangular_prism --comp_objects triangular_prism &
wait
python partzoom/rc_report_d.py > $D/report_d.log 2>&1 && mark REPORT_D_DONE || mark REPORT_D_FAILED
cd .. && git add code/partzoom/eval_rollouts.py code/partzoom/rc_report_d.py code/partzoom/tmux/rc_d.sh results/read_compensate \
  && git -c user.name=ishita -c user.email=ishita21953@gmail.com commit -q -m "Read & Compensate (d): shape-aware variant on sort

eval_rollouts.py --approach_objects / --comp_objects; star and moon uncorrected, cube approach probe only, prism
approach probe + in-hand compensation. Same-session control. rc_report_d.py -> results/read_compensate/shape_aware.md
(per shape vs control, (b) and (c); prism release xy for (b), (c), (d))." \
  && cd code && mark COMMITTED_D $(git rev-parse --short HEAD) || { cd code; mark COMMIT_D_FAILED; }
mark D_ALL_DONE
