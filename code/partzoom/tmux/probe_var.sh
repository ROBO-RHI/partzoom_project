#!/bin/bash
# Round 6b follow-up, window "probevar": kf-0 probe features with box / all / radius pooling for
# baseline_lr1e5 (Harsh's, read-only) and baseline_lr1e5_s1, then train-only fits and exports.
main() {
cd ~/ishita_work/code && source partzoom/env.sh
export PYTHONDONTWRITEBYTECODE=1
D=logs_partzoom/r6; LOG=$D/pipeline.log; O=eval_logs/partzoom/r6/probe_var; mkdir -p $O
mark() { echo "$* $(date)" | tee -a $LOG; }
for m in "baseline_lr1e5|$HOME/3d_diffuser_actor/train_logs/partzoom/baseline_lr1e5/last.pth" \
         "baseline_lr1e5_s1|$HOME/ishita_work/code/train_logs/partzoom_r5/baseline_lr1e5_s1/last.pth"; do
  IFS='|' read -r N C <<< "$m"
  mark PROBEVAR_START $N
  python partzoom/probe_variants.py extract --checkpoint $C --out $O/$N.npz > $D/probevar_$N.log 2>&1 \
    && python partzoom/probe_variants.py fit --features $O/$N.npz --export_dir $O/$N \
       --report ../results/r6_probe_variants_$N.md >> $D/probevar_$N.log 2>&1 \
    && mark PROBEVAR_DONE $N || mark PROBEVAR_FAILED $N
done
}
main "$@"; exit
