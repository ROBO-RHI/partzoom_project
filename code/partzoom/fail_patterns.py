"""Failure-pattern analysis of closed-loop rollouts (100 test scenes per task).

Uses only the per-episode logs (success, steps, predicted keyposes incl. gripper
command per step). For every failed episode it derives:
  - gripper program: sequence of open/close commands (e.g. O C C O O ...)
  - phase reached: never grasped / grasped but never released / released (placed) /
    multiple grasp attempts
  - end behaviour over the last 6 steps: stuck (re-predicts ~the same pose),
    oscillating (alternates between two poses), or wandering
and compares failure overlap across models (are the same scenes hard for everyone?).

usage: python partzoom/fail_patterns.py [model ...]
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent / "eval_logs/partzoom"
TASKS = ["insert_onto_square_peg", "place_shape_in_shape_sorter", "slide_block_to_color_target"]
SHORT = dict(zip(TASKS, ["insert peg", "sort shape", "slide block"]))
DEFAULT = ["released", "released_part", "baseline_lr2e5", "both_lr2e5", "baseline_lr1e5", "both_lr1e5"]


def load(name, task):
    f = ROOT / name / f"{task}.jsonl"
    recs = {}
    for line in open(f):
        r = json.loads(line)
        if r["episode"] < 100:
            recs[r["episode"]] = r
    return recs


def program(r):
    g = [int(round(k[7])) for k in r["pred_keyposes"]]   # 1 = open, 0 = close
    return "".join("O" if x else "C" for x in g)


def phase(prog, task):
    if task == "slide_block_to_color_target":
        return "push task (gripper stays closed)"
    closes = sum(1 for a, b in zip("O" + prog, prog) if a == "O" and b == "C")
    if closes == 0:
        return "never grasped"
    if closes >= 2:
        return "multiple grasp attempts"
    last_c = prog.rfind("C")
    if last_c == len(prog) - 1:
        return "grasped, never released"
    return "grasped and released, task not satisfied"


def end_behaviour(r, k=6):
    P = np.array([p[:3] for p in r["pred_keyposes"]])[-k:]
    if len(P) < 4:
        return "short"
    d1 = np.linalg.norm(np.diff(P, axis=0), axis=1)            # consecutive moves
    d2 = np.linalg.norm(P[2:] - P[:-2], axis=1)                 # vs two steps back
    if np.median(d1) < 0.01:
        return "stuck (repeats ~same pose)"
    if np.median(d2) < 0.01 and np.median(d1) > 0.02:
        return "oscillates between two poses"
    return "keeps moving / wandering"


def main():
    names = sys.argv[1:] or DEFAULT
    names = [n for n in names if all((ROOT / n / f"{t}.jsonl").exists() for t in TASKS)]
    data = {n: {t: load(n, t) for t in TASKS} for n in names}
    names = [n for n in names if all(len(data[n][t]) == 100 for t in TASKS)]
    print(f"models with 100 scenes x 3 tasks: {', '.join(names)}\n")

    for t in TASKS:
        print(f"## {SHORT[t]}\n")
        # success timing
        print("| model | success | success at demo length | success later (recovered) | mean steps to success |")
        print("|---|---|---|---|---|")
        for n in names:
            rs = data[n][t].values()
            s = [r for r in rs if r["success"]]
            on = sum(r["steps"] <= r["n_demo_keyframes"] for r in s)
            print(f"| {n} | {len(s)} | {on} | {len(s) - on} | "
                  f"{np.mean([r['steps'] for r in s]):.2f} |")
        print()
        # failure phases and end behaviour
        print("| model | failures | " + " | ".join(
            ["never grasped", "grasped, never released", "released, not satisfied",
             "multiple grasps"] if t != TASKS[2] else ["push"]) +
              " | stuck | oscillating | wandering | planner errors |")
        cols = (["never grasped", "grasped, never released",
                 "grasped and released, task not satisfied", "multiple grasp attempts"]
                if t != TASKS[2] else ["push task (gripper stays closed)"])
        print("|---|---|" + "---|" * (len(cols) + 4))
        for n in names:
            fails = [r for r in data[n][t].values() if not r["success"]]
            ph = Counter(phase(program(r), t) for r in fails)
            eb = Counter(end_behaviour(r) for r in fails)
            pe = sum(r["fail_type"].startswith("planning") for r in fails)
            print(f"| {n} | {len(fails)} | " + " | ".join(str(ph[c]) for c in cols) +
                  f" | {eb['stuck (repeats ~same pose)']} | {eb['oscillates between two poses']} | "
                  f"{eb['keeps moving / wandering']} | {pe} |")
        print()
        # overlap: how many models fail each scene
        nf = Counter()
        for e in range(100):
            nf[sum(not data[n][t][e]["success"] for n in names)] += 1
        print(f"Scenes by number of models (of {len(names)}) that fail them: " +
              ", ".join(f"{k} models: {nf[k]}" for k in range(len(names) + 1)))
        allfail = [e for e in range(100) if all(not data[n][t][e]["success"] for n in names)]
        # per-variation failure rate (pooled over models)
        byvar = defaultdict(lambda: [0, 0])
        for n in names:
            for r in data[n][t].values():
                byvar[r["variation"]][0] += (not r["success"])
                byvar[r["variation"]][1] += 1
        worst = sorted(byvar.items(), key=lambda kv: -kv[1][0] / kv[1][1])[:5]
        print("Hardest variations (pooled failure rate): " +
              ", ".join(f"var{v} {100*a/b:.0f}% ({b // len(names)} scenes)" for v, (a, b) in worst))
        # typical gripper programs of the failures (most common, released model + baseline)
        progs = Counter(program(r)[:8] for n in names for r in data[n][t].values() if not r["success"])
        print("Most common failing gripper programs (first 8 steps; O=open, C=close): " +
              ", ".join(f"{p} x{c}" for p, c in progs.most_common(4)))
        okprogs = Counter(program(r) for n in names for r in data[n][t].values() if r["success"])
        print("Most common successful programs: " +
              ", ".join(f"{p} x{c}" for p, c in okprogs.most_common(3)))
        print(f"Scenes failed by every model: {len(allfail)} {allfail[:15]}\n")


if __name__ == "__main__":
    main()
