#!/bin/bash
# Read & Compensate steps 2-6, unattended. Starts when round 7 (r7_train.sh / r7_eval.sh) marks ALL_DONE.
#   2-3. probes on baseline_lr1e5's coarse tokens (rc_probe.py): in-hand (12 cm around the tip) and kf-0 approach
#        (pooled vs per shape, box vs 12 cm radius)
#   gate. rc_decide.py: does baseline_canon beat baseline_lr1e5 (round 7)? -> step 6
#   4-5. closed loop, test 0-99, insert + sort, 2 workers, one session: control, (a) probe approach,
#        (b) probe approach + in-hand release compensation, (c) oracle approach + oracle compensation
#   6.   if the gate passed: probes refit on baseline_canon's tokens, (b) on baseline_canon
#   then rc_report.py -> results/read_compensate/, the RESULTS.md section (between RC markers, before
#   "## 1. Protocol"), and a LOCAL commit as ishita (no push: that needs the user's token).
cd ~/work/from_harsh/ishita_work/code && source partzoom/env.sh
export PYTHONDONTWRITEBYTECODE=1
D=logs_partzoom/read_comp; LOG=$D/pipeline.log; E=eval_logs/partzoom/read_comp; C=$D/claims; mkdir -p $C $E
mark() { echo "$* $(date)" | tee -a $LOG; }
has() { grep -q "^$1 " $LOG 2>/dev/null; }
until grep -q "^ALL_DONE " logs_partzoom/r7/pipeline.log 2>/dev/null; do sleep 120; done
has RC_START || mark RC_START
cp data/partzoom/packaged_canon/manifest.json ../results/r7_canon/relabel_manifest.json 2>/dev/null

probes() {  # NAME CKPT
  local P=$E/probes/$1
  has "PROBES_DONE $1" && return 0
  mark PROBES_START $1
  python partzoom/rc_probe.py inhand-extract --checkpoint $2 --out $E/feat/inhand_$1.npz > $D/probe_$1.log 2>&1 \
  && python partzoom/rc_probe.py inhand-fit --features $E/feat/inhand_$1.npz --out_dir $P >> $D/probe_$1.log 2>&1 \
  && python partzoom/rc_probe.py kf0-extract --checkpoint $2 --out $E/feat/kf0_$1.npz >> $D/probe_$1.log 2>&1 \
  && python partzoom/rc_probe.py kf0-fit --features $E/feat/kf0_$1.npz --out_dir $P >> $D/probe_$1.log 2>&1 \
  && { mark PROBES_DONE $1; return 0; } || { mark PROBES_FAILED $1; return 1; }
}
B=train_logs/partzoom/baseline_lr1e5/last.pth; K=train_logs/partzoom_r7/baseline_canon/last.pth
probes baseline_lr1e5 $B
python partzoom/rc_decide.py > $D/gate.log 2>&1; GATE=$(tail -1 $D/gate.log); has "GATE" || mark GATE $GATE
[ "$GATE" = YES ] && probes baseline_canon $K

P0=$E/probes/baseline_lr1e5; P1=$E/probes/baseline_canon
args() { case $1 in
  control)          echo "--checkpoint $B --release_log 1";;
  probe_approach)   echo "--checkpoint $B --oracle_grasp_yaw 3 --probe_params $P0/approach_probe.npz --probe_pool box --approach_nearest current --release_log 1";;
  probe_comp)       echo "--checkpoint $B --oracle_grasp_yaw 3 --probe_params $P0/approach_probe.npz --probe_pool box --approach_nearest current --release_comp 1 --inhand_params $P0/inhand_probe.npz";;
  oracle_comp)      echo "--checkpoint $B --oracle_grasp_yaw 2 --approach_nearest current --release_comp 2";;
  canon_probe_comp) echo "--checkpoint $K --oracle_grasp_yaw 3 --probe_params $P1/approach_probe.npz --probe_pool box --approach_nearest current --release_comp 1 --inhand_params $P1/inhand_probe.npz";;
esac; }
JOBS=""
for r in control probe_comp probe_approach oracle_comp; do
  if [ $r = control ] || has "PROBES_DONE baseline_lr1e5" || [ $r = oracle_comp ]; then
    JOBS+=" $r/place_shape_in_shape_sorter $r/insert_onto_square_peg"; fi
done
[ "$GATE" = YES ] && has "PROBES_DONE baseline_canon" && JOBS+=" canon_probe_comp/place_shape_in_shape_sorter canon_probe_comp/insert_onto_square_peg"
worker() {
  for job in $JOBS; do
    R=${job%/*}; T=${job#*/}
    has "EVAL_DONE $job" && continue
    mkdir $C/${R}_$T 2>/dev/null || continue
    mkdir -p $E/$R; mark EVAL_START $job worker$1
    xvfb-run -a -s "-screen 0 1024x768x24" python partzoom/eval_rollouts.py $(args $R) --tasks $T --episodes 0:100 \
      --seed_dir data/partzoom/seeds/test --output $E/$R/$T.jsonl --max_steps 12 --grasp_metrics 1 \
      --token_mode fps --region_source none > $D/eval_${R}_$T.log 2>&1
    n=$(wc -l < $E/$R/$T.jsonl 2>/dev/null || echo 0)
    [ "$n" -eq 100 ] && mark EVAL_DONE $job n=$n || mark EVAL_FAILED $job n=$n
  done
}
worker 1 & sleep 60; worker 2 & wait
mark EVAL_ALL

python partzoom/rc_report.py > $D/report.log 2>&1 && mark REPORT_DONE || mark REPORT_FAILED
if [ -f ../results/read_compensate/RESULTS_section.md ]; then
  python - <<'PY'
from pathlib import Path
p = Path("../RESULTS.md"); s = p.read_text()
sec = Path("../results/read_compensate/RESULTS_section.md").read_text()
block = "<!-- RC:BEGIN -->\n" + sec + "<!-- RC:END -->\n\n"
if "<!-- RC:BEGIN -->" in s:
    i, j = s.index("<!-- RC:BEGIN -->"), s.index("<!-- RC:END -->") + len("<!-- RC:END -->\n\n")
    s = s[:i] + block + s[j:]
else:
    k = s.index("## 1. Protocol")
    s = s[:k] + block + s[k:]
p.write_text(s)
PY
  mark RESULTS_MD_UPDATED
fi
cd .. && git add code/partzoom/{inhand_collect,rc_probe,rc_comp,rc_decide,rc_report,canon_relabel,canon_simcheck,canon_report}.py \
  code/partzoom/{eval_rollouts,grasp_metrics,offline_eval}.py \
  code/partzoom/tmux/{r7_train,r7_eval,rc_collect,rc_collect_wide,rc_pipeline}.sh \
  results/r7_canon.md results/r7_canon results/read_compensate RESULTS.md 2>/dev/null
git -c user.name=ishita -c user.email=ishita21953@gmail.com commit -q -m "Round 7 (canonical grasp labels) and Read & Compensate (probes, release compensation)

Round 7: canon_relabel.py (option (a) relabel), canon_simcheck.py, r7_train/r7_eval pipelines, canon_report.py
-> results/r7_canon.md. Read & Compensate: inhand_collect.py (scripted grasps with random in-hand offsets),
rc_probe.py (in-hand and kf-0 approach probes), rc_comp.py + eval_rollouts.py --release_comp/--release_log/
--approach_nearest, rc_decide.py (step-6 gate), rc_report.py -> results/read_compensate/ and a RESULTS.md section." \
  && cd code && mark COMMITTED_LOCAL $(git rev-parse --short HEAD) || { cd code; mark COMMIT_FAILED; }
mark RC_ALL_DONE
