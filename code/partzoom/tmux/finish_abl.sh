#!/bin/bash
# Finish an ablation's evaluation (copy test 0/+-10 on peg and sorter, then slide block) after a given marker,
# so it never shares the T4 with a training run. usage: finish_abl.sh NAME WAIT_MARKER
source ~/3d_diffuser_actor/partzoom/tmux/common.sh
NAME=$1; WAIT=$2
until has "$WAIT"; do sleep 30; done
# reference for the quick probes: the baseline on the same dart8 subset / val views (once)
if [ ! -f eval_logs/dart_probe/quick/baseline_lr1e5_dart8_train.json ]; then
  python partzoom/dart_probe.py --checkpoint train_logs/partzoom/baseline_lr1e5/last.pth --dart_dir data/partzoom/dart8 --split train \
    --seeds 1 --limit 20 --out eval_logs/dart_probe/quick/baseline_lr1e5_dart8_train.json 2>&1 | grep follow
  python partzoom/dart_probe.py --checkpoint train_logs/partzoom/baseline_lr1e5/last.pth --dart_dir data/partzoom/dart_val --split val \
    --seeds 1 --out eval_logs/dart_probe/quick/baseline_lr1e5_val1.json 2>&1 | grep follow
  python partzoom/dart_probe.py --checkpoint train_logs/partzoom/dart8_p1/last.pth --dart_dir data/partzoom/dart8 --split train \
    --seeds 1 --limit 20 --out eval_logs/dart_probe/quick/dart8_p1_train.json 2>&1 | grep follow
  for M in dart8_p1 dart_lr1e5 baseline_lr1e5; do
    python partzoom/dart_losscheck.py train_logs/partzoom/$M/last.pth data/partzoom/dart8 10 2>&1 | grep "mean loss" | tee logs_partzoom/losscheck_$M.log
  done
  mark QUICK_REF_DONE
fi
for TK in insert_onto_square_peg place_shape_in_shape_sorter; do
  CONDS=""
  for D in 0 10 -10; do
    f=eval_logs/copy/$NAME/pre_${D}_$TK.jsonl
    [ -f $f ] && [ $(wc -l < $f) -ge 100 ] || CONDS="$CONDS $D|2"
  done
  [ -n "$CONDS" ] && partzoom/tmux/copy_b.sh $TK $NAME "$CONDS"
done
mark ABL_COPY_DONE $NAME
TK=slide_block_to_color_target
f=eval_logs/partzoom/$NAME/$TK.jsonl
if ! [ -f $f ] || [ $(wc -l < $f) -lt 100 ]; then
  xvfb-run -a -s "-screen 0 1024x768x24" python partzoom/eval_rollouts.py --checkpoint train_logs/partzoom/$NAME/last.pth \
    --tasks $TK --episodes 0:100 --seed_dir data/partzoom/seeds/test --output $f \
    --max_steps 12 --token_mode fps --region_source none 2>&1 | tee -a logs_partzoom/eval_${NAME}_${TK}.log \
    | grep --line-buffered -E "success=|Traceback|Error"
fi
mark ABL_ALL_DONE $NAME
exec bash
