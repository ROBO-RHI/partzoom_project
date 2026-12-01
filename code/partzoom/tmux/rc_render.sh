#!/bin/bash
# Presentation renders: re-run selected test scenes with --frames_dir (front camera, every 2nd physics step).
# insert ep 0: control vs (b) probe_comp; sort ep 13 (prism): control vs (f) refit_search. Close-up look-at camera.
cd ~/work/from_harsh/ishita_work/code && source partzoom/env.sh
export PYTHONDONTWRITEBYTECODE=1
R=eval_logs/partzoom/read_comp; O=eval_logs/partzoom/renders_close; mkdir -p $O
P0=$R/probes/baseline_lr1e5; P1=$R/probes/refit
B="--checkpoint train_logs/partzoom/baseline_lr1e5/last.pth --seed_dir data/partzoom/seeds/test --max_steps 12 --grasp_metrics 1 --token_mode fps --region_source none --frames_dir $O/frames --frame_res 1024 768 --frame_fov 50 --frame_every 1"
CTRL="--release_log 1"
INS="--oracle_grasp_yaw 3 --probe_params $P0/approach_probe.npz --probe_pool box --approach_nearest current --release_comp 1 --inhand_params $P0/inhand_probe.npz"
SRT="--oracle_grasp_yaw 3 --probe_params $P1/approach_probe.npz --probe_pool box --approach_nearest current --release_comp 1 --inhand_params $P0/inhand_probe.npz --approach_objects cube triangular_prism --comp_objects triangular_prism --search_objects cube triangular_prism"
go() {  # NAME TASK EPS ARGS...
  local N=$1 T=$2 E=$3; shift 3
  nice -n 19 xvfb-run -a -s "-screen 0 1024x768x24" python partzoom/eval_rollouts.py $B --frames_dir $O/frames/$N \
    --tasks $T --episodes $E --output $O/$N/$T.jsonl "$@" > $O/$N.log 2>&1
  echo "$N $(tail -1 $O/$N.log)"
}
CI="--frame_lookat 0.80 -0.25 1.12 0.37 0.10 0.79"; CS="--frame_lookat 0.62 -0.35 1.15 0.19 0.0 0.82"
go control insert_onto_square_peg 0:1 $CTRL $CI
go method insert_onto_square_peg 0:1 $INS $CI
go control place_shape_in_shape_sorter 13:14 $CTRL $CS
go method place_shape_in_shape_sorter 13:14 $SRT $CS
echo RENDER_DONE
