#!/bin/bash
# Read & Compensate (f): 300 new cube + 300 new prism kf-0 scenes (rc_newscenes.py, two workers), refit the cube and
# prism approach heads (rc_probe.py kf0-refit, gate: prism held-out mean < 8 deg and below the current head); if the
# gate passes, sort closed loop, test 0-99, session 4: control + (f) = (d) + contact search with the new probes.
# Then rc_report_f.py -> results/read_compensate/approach_refit.md and a local commit as ishita.
cd ~/work/from_harsh/ishita_work/code && source partzoom/env.sh
export PYTHONDONTWRITEBYTECODE=1
D=logs_partzoom/read_comp; LOG=$D/pipeline.log; R=eval_logs/partzoom/read_comp; E=$R/session4; mkdir -p $E $R/feat
P0=$R/probes/baseline_lr1e5; P1=$R/probes/refit; T=place_shape_in_shape_sorter
mark() { echo "$* $(date)" | tee -a $LOG; }
mark F_START
for o in cube triangular_prism; do
  [ -f $R/feat/newscenes_$o.npz ] || xvfb-run -a -s "-screen 0 1024x768x24" python partzoom/rc_newscenes.py --objects $o --n 300 \
    --out $R/feat/newscenes_$o.npz > $D/newscenes_$o.log 2>&1 &
  sleep 30
done
wait
[ -f $R/feat/newscenes_cube.npz ] && [ -f $R/feat/newscenes_triangular_prism.npz ] && mark NEWSCENES_DONE || { mark NEWSCENES_FAILED; exit 1; }
python partzoom/rc_probe.py kf0-refit --features $R/feat/kf0_baseline_lr1e5.npz --base_probe $P0/approach_probe.npz \
  --newscenes $R/feat/newscenes_cube.npz $R/feat/newscenes_triangular_prism.npz --holdout 50 --out_dir $P1 > $D/refit.log 2>&1 \
  && mark REFIT_DONE $(tail -1 $D/refit.log) || { mark REFIT_FAILED; exit 1; }
if tail -1 $D/refit.log | grep -q "GATE YES"; then
  run() {  # NAME ARGS...
    local N=$1; shift; mkdir -p $E/$N; mark EVAL_START session4/$N/$T
    xvfb-run -a -s "-screen 0 1024x768x24" python partzoom/eval_rollouts.py --checkpoint train_logs/partzoom/baseline_lr1e5/last.pth \
      --tasks $T --episodes 0:100 --seed_dir data/partzoom/seeds/test --output $E/$N/$T.jsonl --max_steps 12 \
      --grasp_metrics 1 --token_mode fps --region_source none "$@" > $D/eval_s4_$N.log 2>&1
    n=$(wc -l < $E/$N/$T.jsonl 2>/dev/null || echo 0)
    [ "$n" -eq 100 ] && mark EVAL_DONE session4/$N/$T n=$n || mark EVAL_FAILED session4/$N/$T n=$n
  }
  run control --release_log 1 &
  sleep 60
  run refit_search --oracle_grasp_yaw 3 --probe_params $P1/approach_probe.npz --probe_pool box --approach_nearest current \
    --release_comp 1 --inhand_params $P0/inhand_probe.npz --approach_objects cube triangular_prism \
    --comp_objects triangular_prism --search_objects cube triangular_prism &
  wait
fi
python partzoom/rc_report_f.py > $D/report_f.log 2>&1 && mark REPORT_F_DONE || mark REPORT_F_FAILED
cd .. && git add code/partzoom/rc_newscenes.py code/partzoom/rc_probe.py code/partzoom/rc_report_f.py code/partzoom/tmux/rc_f.sh \
  code/eval_logs/partzoom/read_comp/probes/refit/approach_refit.json results/read_compensate -f 2>/dev/null; \
git add code/partzoom/rc_newscenes.py code/partzoom/rc_probe.py code/partzoom/rc_report_f.py code/partzoom/tmux/rc_f.sh results/read_compensate \
  && git -c user.name=ishita -c user.email=ishita21953@gmail.com commit -q -m "Read & Compensate (f): approach probes refit with 300 new cube and prism scenes

rc_newscenes.py (kf-0 scenes from fresh seeds, true yaw, no demos), rc_probe.py kf0-refit (gate: prism held-out
< 8 deg), and if passed sort closed loop with (d) + contact search using the new probes, same-session control.
rc_report_f.py -> results/read_compensate/approach_refit.md" \
  && cd code && mark COMMITTED_F $(git rev-parse --short HEAD) || { cd code; mark COMMIT_F_FAILED; }
mark F_ALL_DONE
