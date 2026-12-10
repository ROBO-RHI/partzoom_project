#!/bin/bash
# DART ablations (after dart_lr1e5 had no effect). usage: abl.sh 1|2
#  1: dart8_p1 = synthetic rotated pre-grasps, 8 per demo (dart + dart_more), swapped in with p = 1.0
#  2: dpol_p1  = the policy's own predicted pre-grasps (baseline_lr1e5, 6 seeds/demo, symmetry-relabelled), p = 1.0
# Same recipe as baseline_lr1e5 otherwise. Trainings run one at a time (worker 2 waits for worker 1's training).
source ~/3d_diffuser_actor/partzoom/tmux/common.sh
W=$1
if [ "$W" = 1 ]; then
  NAME=dart8_p1; DIR=data/partzoom/dart8
  until has "DART_MORE_DONE insert_onto_square_peg" && has "DART_MORE_DONE place_shape_in_shape_sorter"; do sleep 60; done
  if ! has "DART8_MERGED"; then
    python - <<'PY'
import glob, pickle, blosc
from pathlib import Path
for f in glob.glob("data/partzoom/dart/*/ep*.dat"):
    rel = Path(f).relative_to("data/partzoom/dart")
    a = pickle.loads(blosc.decompress(open(f, "rb").read()))
    g = Path("data/partzoom/dart_more") / rel
    if g.exists():
        a["alts"] += pickle.loads(blosc.decompress(open(g, "rb").read()))["alts"]
    o = Path("data/partzoom/dart8") / rel; o.parent.mkdir(parents=True, exist_ok=True)
    open(o, "wb").write(blosc.compress(pickle.dumps(a)))
print("merged", len(glob.glob("data/partzoom/dart8/*/ep*.dat")))
PY
    mark DART8_MERGED
  fi
else
  NAME=dpol_p1; DIR=data/partzoom/dart_policy
  for TK in insert_onto_square_peg place_shape_in_shape_sorter; do
    has "DPOL_GEN_DONE $TK" && continue
    xvfb-run -a python partzoom/dart_gen.py --task $TK --k 6 --policy train_logs/partzoom/baseline_lr1e5/last.pth \
      --out $DIR 2>&1 | tee logs_partzoom/dpol_gen_$TK.log | grep --line-buffered -E "^DONE|Error|Traceback"
    grep -q "^DONE" logs_partzoom/dpol_gen_$TK.log && mark DPOL_GEN_DONE $TK || { echo "gen failed"; exec bash; }
  done
fi
python partzoom/dart_selftest.py 100 $DIR || { echo "self-test failed"; exec bash; }
if ! has "TRAIN_DONE $NAME"; then
  [ "$W" = 2 ] && { echo "waiting for dart8_p1 training"; until has "TRAIN_DONE dart8_p1"; do sleep 60; done; }
  mark TRAIN_START $NAME
  partzoom/train_variant.sh $NAME 4000 --token_mode fps --lr 1e-5 --dart_dir $DIR --dart_p 1.0
  [ -f train_logs/partzoom/$NAME/last.pth ] || { echo "training failed"; exec bash; }
  mark TRAIN_DONE $NAME
fi
for TK in insert_onto_square_peg place_shape_in_shape_sorter; do
  xvfb-run -a -s "-screen 0 1024x768x24" python partzoom/eval_rollouts.py --checkpoint train_logs/partzoom/$NAME/last.pth \
    --tasks $TK --episodes 0:100 --seed_dir data/partzoom/seeds/test --output eval_logs/partzoom/$NAME/$TK.jsonl \
    --max_steps 12 --token_mode fps --region_source none 2>&1 | tee -a logs_partzoom/eval_${NAME}_${TK}.log \
    | grep --line-buffered -E "success=|Traceback|Error"
done
mark ABL_EVAL_DONE $NAME
for TK in insert_onto_square_peg place_shape_in_shape_sorter; do partzoom/tmux/copy_b.sh $TK $NAME "0|2 10|2 -10|2"; done
mark ABL_COPY_DONE $NAME
TK=slide_block_to_color_target
xvfb-run -a -s "-screen 0 1024x768x24" python partzoom/eval_rollouts.py --checkpoint train_logs/partzoom/$NAME/last.pth \
  --tasks $TK --episodes 0:100 --seed_dir data/partzoom/seeds/test --output eval_logs/partzoom/$NAME/$TK.jsonl \
  --max_steps 12 --token_mode fps --region_source none 2>&1 | tee -a logs_partzoom/eval_${NAME}_${TK}.log \
  | grep --line-buffered -E "success=|Traceback|Error"
mark ABL_ALL_DONE $NAME
exec bash
