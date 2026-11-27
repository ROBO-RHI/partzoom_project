#!/bin/bash
# Round 6b follow-up, window "copytrain": copy slope on the de-copy models' OWN training hovers
# (data/partzoom_decopy/train, first 30 episodes, 1 seed). If decopy_* still copies here, it never fit
# the perturbed samples; if it corrects here but copies on val, it fit them without generalising.
# baseline_lr1e5 (never trained on them) is the reference.
main() {
cd ~/ishita_work/code && source partzoom/env.sh
export PYTHONDONTWRITEBYTECODE=1
D=logs_partzoom/r6; LOG=$D/pipeline.log; OUT=eval_logs/partzoom/r6/perturbed_train; mkdir -p $OUT
mark() { echo "$* $(date)" | tee -a $LOG; }
run() {
  mark COPYTRAIN_START $1
  python partzoom/decopy_eval.py --checkpoint $2 --output $OUT/$1.json --valset data/partzoom_decopy/train \
    --n_episodes 30 --seeds 1 --token_mode fps --region_source part > $D/copytrain_$1.log 2>&1 \
    && mark COPYTRAIN_DONE $1 || mark COPYTRAIN_FAILED $1
}
T=train_logs/partzoom_r6
run decopy_lr1e5 $T/decopy_lr1e5/last.pth &
run decopy_lr1e5_s1 $T/decopy_lr1e5_s1/last.pth &
run baseline_lr1e5 $HOME/3d_diffuser_actor/train_logs/partzoom/baseline_lr1e5/last.pth &
wait
mark COPYTRAIN_ALL_DONE
}
main "$@"; exit
