#!/bin/bash
# Round 6b, windows "pg1"/"pg2": probe-guided approach in closed loop. baseline_lr1e5 (Harsh's
# checkpoint, read-only) on test episodes 0-99 of insert peg and sort shape, --grasp_metrics 1,
# --oracle_grasp_yaw 3: at the open keyposes before the target is first held, the predicted yaw is
# replaced by the yaw of the kf-0 CLIP-coarse linear probe (probe_yaw.py export, fit on train only),
# with the oracle's symmetry handling. Sort is split in two halves (separate files, merged later).
cd ~/ishita_work/code && source partzoom/env.sh
export PYTHONDONTWRITEBYTECODE=1
W=$1
D=logs_partzoom/r6; LOG=$D/pipeline.log
O=eval_logs/partzoom/r6/probe_guided
mkdir -p $D/claims $O
mark() { echo "$* $(date)" | tee -a $LOG; }
has() { grep -q "^$1 " $LOG 2>/dev/null; }
source partzoom/tmux/claim.sh
C=$HOME/3d_diffuser_actor/train_logs/partzoom/baseline_lr1e5/last.pth
PP=$O/probe_clip_coarse_kf0.npz
JOBS=("place_shape_in_shape_sorter|0:50" "place_shape_in_shape_sorter|50:100" "insert_onto_square_peg|0:100")
for job in "${JOBS[@]}"; do
  IFS='|' read -r TK EPS <<< "$job"
  J=${TK}_${EPS/:/-}
  has "PG_DONE $J" && continue
  claim pg__$J || continue
  mark PG_START $J worker$W
  xvfb-run -a -s "-screen 0 1024x768x24" python partzoom/eval_rollouts.py \
    --checkpoint $C --tasks $TK --episodes $EPS --seed_dir data/partzoom/seeds/test \
    --output $O/$J.jsonl --max_steps 12 --grasp_metrics 1 --token_mode fps --region_source none \
    --oracle_grasp_yaw 3 --probe_params $PP 2>&1 \
    | tee -a $D/pg_$J.log | grep --line-buffered -E "success=|Traceback|Error"
  mark PG_DONE $J n=$(wc -l < $O/$J.jsonl) worker$W
done
mark PGQ_WORKER_DONE worker$W
