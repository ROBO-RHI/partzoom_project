#!/bin/bash
# DART fine-tune, window "dart": generate perturbed pre-grasp alternatives, self-test the loader, train
# dart_lr1e5 (= baseline_lr1e5 recipe + --dart_p 0.5), then closed-loop eval on 100 scenes x 3 tasks.
source ~/3d_diffuser_actor/partzoom/tmux/common.sh
for TK in insert_onto_square_peg place_shape_in_shape_sorter; do
  has "DART_GEN_DONE $TK" && continue
  xvfb-run -a python partzoom/dart_gen.py --task $TK --k 2 2>&1 | tee logs_partzoom/dart_gen_$TK.log \
    | grep --line-buffered -E "DONE|Error|Traceback|moved|miss|planning"
  grep -q "^DONE" logs_partzoom/dart_gen_$TK.log || { echo "generation failed for $TK"; exec bash; }
  mark DART_GEN_DONE $TK
done
python partzoom/dart_selftest.py || { echo "loader self-test failed"; exec bash; }
if ! has "TRAIN_DONE dart_lr1e5"; then
  mark TRAIN_START dart_lr1e5
  partzoom/train_variant.sh dart_lr1e5 4000 --token_mode fps --lr 1e-5 --dart_dir data/partzoom/dart --dart_p 0.5
  [ -f train_logs/partzoom/dart_lr1e5/last.pth ] || { echo "training failed, see logs_partzoom/train_dart_lr1e5.log"; exec bash; }
  mark TRAIN_DONE dart_lr1e5
fi
for TK in $TASKS; do
  echo "=== dart_lr1e5 / $TK (episodes 0-99) ==="
  xvfb-run -a -s "-screen 0 1024x768x24" python partzoom/eval_rollouts.py \
    --checkpoint train_logs/partzoom/dart_lr1e5/last.pth --tasks $TK --episodes 0:100 --seed_dir data/partzoom/seeds/test \
    --output eval_logs/partzoom/dart_lr1e5/$TK.jsonl --max_steps 12 --token_mode fps --region_source none 2>&1 \
    | tee -a logs_partzoom/eval_dart_lr1e5_${TK}.log | grep --line-buffered -E "success=|Traceback|Error"
done
mark DART_EVAL_DONE
exec bash
