#!/bin/bash
# Read & Compensate step 1 (in-hand probe data), run beside the round-7 canonical training.
# One CPU-only worker under nice -n 19 (CUDA hidden). Watchdog: SIGSTOP the worker's process group if
# MemAvailable < 2 GB or the training rate over the last 3 min drops > 20% below BASE it/s (measured before
# start, with r7 eval worker 1 running); SIGCONT after >= 5 min paused once MemAvailable >= 2.5 GB.
cd ~/work/from_harsh/ishita_work/code && source partzoom/env.sh
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
D=logs_partzoom/read_comp; LOG=$D/pipeline.log; OUT=eval_logs/partzoom/read_comp/inhand
BASE=${BASE:-1.11}
mark() { echo "$* $(date)" | tee -a $LOG; }
setsid bash -c "nice -n 19 xvfb-run -a -s '-screen 0 1024x768x24' python partzoom/inhand_collect.py --split train --episodes 0:100 --seed 0 --out $OUT \
  && nice -n 19 xvfb-run -a -s '-screen 0 1024x768x24' python partzoom/inhand_collect.py --split val --episodes 0:20 --seed 1 --out $OUT" \
  > $D/collect.log 2>&1 &
PG=$!; mark COLLECT_START pgid=$PG base=$BASE
iters() {  # current iteration of the newest growing training log, or empty if none moved in 2 min
  f=$(ls -t logs_partzoom/train_baseline_canon*.log 2>/dev/null | head -1)
  [ -n "$f" ] && [ $(( $(date +%s) - $(stat -c %Y $f) )) -lt 120 ] || return
  tail -c 400 $f | tr '\r' '\n' | grep -o '[0-9]*/4000' | tail -1 | cut -d/ -f1; }
declare -a H; paused=0; since=0
while kill -0 $PG 2>/dev/null; do
  sleep 60
  mem=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); now=$(date +%s); it=$(iters)
  H+=("$now:${it:--}"); [ ${#H[@]} -gt 4 ] && H=("${H[@]:1}")
  rate=""; o=${H[0]}; if [ ${#H[@]} -eq 4 ] && [ "${o#*:}" != "-" ] && [ -n "$it" ] && [ "$it" -ge "${o#*:}" ]; then
    rate=$(awk -v a=${o#*:} -v b=$it -v t0=${o%:*} -v t1=$now 'BEGIN{printf "%.3f",(b-a)/(t1-t0)}'); fi
  if [ $paused = 0 ]; then
    slow=$([ -n "$rate" ] && awk -v r=$rate -v b=$BASE 'BEGIN{print (r<0.8*b)?1:0}' || echo 0)
    if [ $mem -lt 2048 ] || [ "$slow" = 1 ]; then
      kill -STOP -- -$PG; paused=1; since=$now; H=(); mark PAUSE mem=${mem}MB rate=${rate:-na}
    fi
  elif [ $((now - since)) -ge 300 ] && [ $mem -ge 2560 ]; then
    kill -CONT -- -$PG; paused=0; H=(); mark RESUME mem=${mem}MB
  fi
  echo "$(date +%T) mem=${mem}MB it=${it:--} rate=${rate:-na} paused=$paused" >> $D/watchdog.log
done
wait $PG; rc=$?
ntr=$(ls $OUT/train 2>/dev/null | wc -l); nva=$(ls $OUT/val 2>/dev/null | wc -l)
[ $rc = 0 ] && mark COLLECT_DONE train=$ntr val=$nva || mark COLLECT_FAILED rc=$rc train=$ntr val=$nva
