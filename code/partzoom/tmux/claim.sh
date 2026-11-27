# Sourced by the queue scripts (needs $D). Round-6b race fix: in round 6b two eval workers both passed a
# bare `mkdir` claim for the same job and appended to the same file. Now
#   claim JOB      succeeds for exactly one worker: the check-and-mkdir runs under an exclusive flock on
#                  $D/claims/.lock, and the claim directory persists across worker restarts;
#   complete F N   true only if F has N records and N unique (task, episode) pairs.
# eval_rollouts.py also refuses to start on an --output another process is writing (flock on F.lock).
claim() {
  mkdir -p "$D/claims"
  ( flock -x 8 || exit 1
    [ -e "$D/claims/$1" ] && exit 1
    mkdir "$D/claims/$1" ) 8>"$D/claims/.lock"
}
complete() {
  python3 - "$1" "$2" <<'P'
import json, sys
try:
    L = [json.loads(l) for l in open(sys.argv[1])]
except FileNotFoundError:
    sys.exit(1)
u = {(r["task"], r["episode"]) for r in L}
sys.exit(0 if len(L) == len(u) == int(sys.argv[2]) else 1)
P
}
