#!/bin/bash
# Does part focus / zoom help once the yaw is right? Aligned-approach oracle (PRIVILEGED, comp_eval.py
# --pre_delta align) and same-harness controls for both_lr1e5 (part sampling + zoom, oracle part regions)
# and c2f_lr1e5 (coarse-to-fine, no regions), 100 test scenes per task. Reference: baseline_lr1e5 in
# eval_logs/copy/pre_align_<task>.jsonl (aligned) and eval_logs/comp/none_<task>.jsonl (control).
# Runs next to the DART pipeline (one extra eval worker). Window "zoomalign".
source ~/3d_diffuser_actor/partzoom/tmux/common.sh
OUT=eval_logs/zoomalign
declare -A FL=( [both_lr1e5]="--token_mode part --zoom 1 --region_source part"
                [c2f_lr1e5]="--token_mode fps --region_source none --c2f 1 --c2f_passes 2" )
JOBS=("both_lr1e5|align|insert_onto_square_peg" "c2f_lr1e5|align|insert_onto_square_peg"
      "both_lr1e5|none|insert_onto_square_peg"  "c2f_lr1e5|none|insert_onto_square_peg"
      "both_lr1e5|align|place_shape_in_shape_sorter" "c2f_lr1e5|align|place_shape_in_shape_sorter"
      "both_lr1e5|none|place_shape_in_shape_sorter"  "c2f_lr1e5|none|place_shape_in_shape_sorter")
for job in "${JOBS[@]}"; do
  IFS='|' read -r M COND T <<< "$job"
  has "ZA_DONE $M $COND $T" && continue
  mkdir -p $OUT/$M
  PD=""; [ "$COND" = align ] && PD="--pre_delta align"
  mark ZA_START $M $COND $T
  xvfb-run -a python partzoom/comp_eval.py --checkpoint train_logs/partzoom/$M/last.pth --task $T --mode none \
    --ref eval_logs/comp/ref_$T.json --episodes 0:100 --max_steps 12 $PD ${FL[$M]} \
    --out $OUT/$M/${COND}_$T.jsonl 2>&1 | grep --line-buffered -E "^ep|Error|Traceback" \
    | tee -a logs_partzoom/zoomalign_${M}_${COND}_$T.log
  N=$(wc -l < $OUT/$M/${COND}_$T.jsonl)
  if [ "$N" -ge 100 ]; then mark ZA_DONE $M $COND $T; else mark ZA_INCOMPLETE $M $COND $T n=$N; fi
done
mark ZA_ALL_DONE
