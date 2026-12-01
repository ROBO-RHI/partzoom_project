#!/bin/bash
# Read & Compensate variant (e): (d) + contact search before opening (cube, prism), sort, test 0-99,
#   with a same-session control (session 3). Starts after rc_d.sh (E_ALL_DONE).
# Then rc_report_e.py -> results/read_compensate/contact_search.md and a local commit as ishita.
cd ~/work/from_harsh/ishita_work/code && source partzoom/env.sh
export PYTHONDONTWRITEBYTECODE=1
D=logs_partzoom/read_comp; LOG=$D/pipeline.log; E=eval_logs/partzoom/read_comp/session3; mkdir -p $E
P=eval_logs/partzoom/read_comp/probes/baseline_lr1e5; T=place_shape_in_shape_sorter
mark() { echo "$* $(date)" | tee -a $LOG; }
until grep -q "^D_ALL_DONE " $LOG 2>/dev/null; do sleep 60; done
run() {  # NAME ARGS...
  local N=$1; shift; mkdir -p $E/$N; mark EVAL_START session3/$N/$T
  xvfb-run -a -s "-screen 0 1024x768x24" python partzoom/eval_rollouts.py --checkpoint train_logs/partzoom/baseline_lr1e5/last.pth \
    --tasks $T --episodes 0:100 --seed_dir data/partzoom/seeds/test --output $E/$N/$T.jsonl --max_steps 12 \
    --grasp_metrics 1 --token_mode fps --region_source none "$@" > $D/eval_s3_$N.log 2>&1
  n=$(wc -l < $E/$N/$T.jsonl 2>/dev/null || echo 0)
  [ "$n" -eq 100 ] && mark EVAL_DONE session3/$N/$T n=$n || mark EVAL_FAILED session3/$N/$T n=$n
}
run control --release_log 1 &
sleep 60
run contact_search --oracle_grasp_yaw 3 --probe_params $P/approach_probe.npz --probe_pool box --approach_nearest current \
  --release_comp 1 --inhand_params $P/inhand_probe.npz --approach_objects cube triangular_prism --comp_objects triangular_prism --search_objects cube triangular_prism &
wait
python partzoom/rc_report_e.py > $D/report_e.log 2>&1 && mark REPORT_E_DONE || mark REPORT_E_FAILED
cd .. && git add code/partzoom/eval_rollouts.py code/partzoom/rc_comp.py code/partzoom/rc_report_e.py code/partzoom/tmux/rc_e.sh results/read_compensate \
  && git -c user.name=ishita -c user.email=ishita21953@gmail.com commit -q -m "Read & Compensate (e): contact search at the release (cube, prism)

rc_comp.contact_search + eval_rollouts.py --search_objects: with the gripper closed, descend to contact (sensed
from the tip position), press lightly at the predicted xy and 8 spiral offsets (2-6 mm), open where the shape
enters or back at the predicted xy. Same-session control. rc_report_e.py -> results/read_compensate/contact_search.md" \
  && cd code && mark COMMITTED_E $(git rev-parse --short HEAD) || { cd code; mark COMMIT_E_FAILED; }
mark E_ALL_DONE
