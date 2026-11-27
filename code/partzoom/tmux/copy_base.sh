#!/bin/bash
# Round 6b, window "copybase": copy-slope eval of the two baselines (rerun after a file-name parsing
# bug made the first attempt fail at 22:20). The T4 is full while a model trains (13.9 GB), so this
# waits for decopy_lr1e5's training to finish and runs both evals in parallel, before decopy_lr1e5_s1
# starts training (r6_train.sh first runs its offline + copy evals for decopy_lr1e5).
cd ~/ishita_work/code && source partzoom/env.sh
export PYTHONDONTWRITEBYTECODE=1
D=logs_partzoom/r6; LOG=$D/pipeline.log; OUT=eval_logs/partzoom/r6/perturbed
mark() { echo "$* $(date)" | tee -a $LOG; }
has() { grep -q "^$1 " $LOG 2>/dev/null; }
until has "TRAIN_DONE decopy_lr1e5" || has "TRAIN_FAILED decopy_lr1e5"; do sleep 60; done
run() {
  mark COPYEVAL_START $1
  python partzoom/decopy_eval.py --checkpoint $2 --output $OUT/$1.json --token_mode fps --region_source part \
    > $D/copyeval_$1.log 2>&1 && mark COPYEVAL_DONE $1 || mark COPYEVAL_FAILED $1
}
run baseline_lr1e5 $HOME/3d_diffuser_actor/train_logs/partzoom/baseline_lr1e5/last.pth &
run baseline_lr1e5_s1 $HOME/ishita_work/code/train_logs/partzoom_r5/baseline_lr1e5_s1/last.pth &
wait
mark COPYBASE_DONE
