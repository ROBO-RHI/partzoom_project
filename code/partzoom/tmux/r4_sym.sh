#!/bin/bash
# Round 4, window "r4sym": symmetry-aware rotation errors of existing models (offline, val set).
source ~/3d_diffuser_actor/partzoom/tmux/common.sh
mkdir -p eval_logs/offline_sym
T=train_logs/partzoom
for spec in "released|train_logs/diffuser_actor_peract.pth|--token_mode fps --region_source none" \
            "baseline_lr1e5|$T/baseline_lr1e5/last.pth|--token_mode fps --region_source none" \
            "both_lr1e5|$T/both_lr1e5/last.pth|--token_mode part --zoom 1"; do
  IFS='|' read -r N C FLAGS <<< "$spec"
  [ -f eval_logs/offline_sym/$N.json ] && continue
  echo "=== offline poses: $N ==="
  python partzoom/offline_eval.py --checkpoint $C --tasks $TASKS --output eval_logs/offline_sym/$N.json $FLAGS 2>&1 \
    | grep --line-buffered -E "pos |Traceback|Error"
done
python partzoom/sym_rot.py eval_logs/offline_sym/{released,baseline_lr1e5,both_lr1e5}.json | tee logs_partzoom/sym_rot_r4a.md
mark R4SYM_DONE
exec bash
