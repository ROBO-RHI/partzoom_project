#!/bin/bash
# Round 4, window "r4final": offline poses for the new model, symmetry table, tables into the repo.
source ~/3d_diffuser_actor/partzoom/tmux/common.sh
OUT=$HOME/harsh/partzoom_project
echo "waiting for both round-4 eval workers ..."
until [ $(grep -c "^R4EVALQ_DONE" $LOG) -ge 2 ]; do sleep 60; done
C=train_logs/partzoom/c2f_lr1e5/last.pth
for spec in "c2f_lr1e5|--c2f 1 --c2f_passes 2" "c2f_lr1e5_1pass|--c2f 1 --c2f_passes 1"; do
  IFS='|' read -r N FLAGS <<< "$spec"
  [ -f eval_logs/offline_sym/$N.json ] || python partzoom/offline_eval.py --checkpoint $C --tasks $TASKS \
      --token_mode fps --region_source none $FLAGS --output eval_logs/offline_sym/$N.json 2>&1 | grep -E "pos |Error"
  [ -f eval_logs/offline/$N.json ] || cp eval_logs/offline_sym/$N.json eval_logs/offline/$N.json
done
python partzoom/sym_rot.py eval_logs/offline_sym/{released,baseline_lr1e5,both_lr1e5,c2f_lr1e5_1pass,c2f_lr1e5}.json \
  | tee $OUT/results/rotation_symmetry.md
python partzoom/make_package.py --out $OUT 2>&1 | tail -3
python partzoom/extra_tables.py --out $OUT 2>&1 | tail -2
python partzoom/ext_tables.py --out $OUT | tail -30
python partzoom/make_fig.py --out $OUT 2>&1 | tail -2
mark R4_PACKAGE_DONE
exec bash
