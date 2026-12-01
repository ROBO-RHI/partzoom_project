"""Summarise the copying tests.

A (copy_test_offline.py): slope of the predicted yaw response to a yaw perturbation of the gripper-history
  input, per keyframe (images unchanged).
B (comp_eval.py --pre_delta): closed loop; the executed pre-grasp is rotated by delta and we measure how much of
  it the grasp aim keeps: slope = change of the grasp aim yaw (vs delta 0) / -delta; 1 = copies the pre-grasp yaw,
  0 = re-estimates from the object. 'align' (PRIVILEGED) aligns the pre-grasp with the object; full episodes.
usage: python partzoom/copy_summary.py [A|B|AB]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from partzoom.inhand import FOLD  # noqa

TASKS = ["insert_onto_square_peg", "place_shape_in_shape_sorter"]
D = "eval_logs/copy"


def wrap(x, period):
    return (x + period / 2) % period - period / 2


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def summary_a():
    f = Path(D) / "offline_baseline_lr1e5.json"
    if not f.exists():
        return
    rows = json.load(open(f))["rows"]
    print("## A. Offline: response of the predicted yaw to a yaw perturbation of the gripper-history input "
          "(images unchanged), `baseline_lr1e5`, val demos\n")
    print("Slope = predicted yaw change / history yaw change, median over episodes x seeds x deltas "
          "(±5, ±10, ±20°) [interquartile range]. 1 = follows the proprioceptive yaw, 0 = ignores it.\n")
    for task in TASKS:
        tr = [r for r in rows if r["task"] == task]
        if not tr:
            continue
        kfs = sorted({r["kf"] for r in tr})
        print(f"### {task} ({len({r['episode'] for r in tr})} val demos)\n")
        print("| history entries rotated | " + " | ".join(f"kf{k}" for k in kfs) + " |")
        print("|---|" + "---|" * len(kfs))
        for which in ("all", "current"):
            cells = []
            for k in kfs:
                s = np.array([r["resp_deg"] / r["delta"] for r in tr if r["kf"] == k and r["which"] == which])
                cells.append(f"{np.median(s):.2f} [{np.percentile(s, 25):.2f}, {np.percentile(s, 75):.2f}]" if len(s) else "–")
            print(f"| {which} | " + " | ".join(cells) + " |")
        print("\n| kf | " + " | ".join(f"δ = {d:+.0f}°: mean response (deg)" for d in sorted({r['delta'] for r in tr})) + " |")
        print("|---|" + "---|" * len({r['delta'] for r in tr}))
        for k in kfs:
            print(f"| kf{k} | " + " | ".join(f"{np.mean([r['resp_deg'] for r in tr if r['kf'] == k and r['which'] == 'all' and r['delta'] == d]):+.1f}"
                                            for d in sorted({r['delta'] for r in tr})) + " |")
        ps = [r["pos_shift_mm"] for r in tr if r["which"] == "all" and abs(r["delta"]) == 10]
        gf = np.mean([r["grip_flip"] for r in tr if r["which"] == "all"])
        print(f"\nPosition change for ±10°: median {np.median(ps):.1f} mm; gripper open/close prediction flipped in {100 * gf:.1f}% of cases.\n")


def load(fn):
    p = Path(fn) if "/" in fn else Path(D) / fn
    return {r["episode"]: r for r in map(json.loads, open(p))} if p.exists() else None


def summary_b(d=D, model="baseline_lr1e5"):
    print(f"## B. Closed loop ({model}): the executed pre-grasp is rotated by δ; does the grasp keep the rotation?\n")
    print("`baseline_lr1e5`, test scenes 0–99. Grasp aim = object yaw in the gripper frame before the fingers close, "
          "relative to the expert grasp, modulo the object's symmetry. Slope = (aim(δ) − aim(0)) / (−δ): 1 = the "
          "grasp copies the pre-grasp yaw, 0 = it re-estimates the yaw from the object. Cylinder excluded "
          "(continuous symmetry).\n")
    print("| task | δ | n | slope median [IQR] | |grasp cmd − current gripper yaw| median (deg) | grasp aim |yaw| median (deg) |")
    print("|---|---|---|---|---|---|")
    for task in TASKS:
        base = load(f"{d}/pre_0_{task}.jsonl")
        if base is None:
            continue
        dd = d
        for cond in ("0", "10", "-10", "align"):
            R = load(f"{dd}/pre_{cond}_{task}.jsonl")
            if R is None:
                continue
            eps = [e for e in R if e in base and FOLD[R[e]["object"]] and "grasp" in R[e] and "grasp" in base[e]
                   and "pre" in R[e]]
            per = lambda e: 360.0 / FOLD[R[e]["object"]]  # noqa
            sl = "–"
            if cond not in ("0", "align"):
                s = [wrap(R[e]["grasp"]["before"]["yaw_dev_deg"] - base[e]["grasp"]["before"]["yaw_dev_deg"], per(e))
                     / -R[e]["pre"]["delta"] for e in eps]
                sl = f"{np.median(s):.2f} [{np.percentile(s, 25):.2f}, {np.percentile(s, 75):.2f}]"
            cvt = [abs(R[e]["cmd_vs_tip_yaw"][1]) for e in eps if len(R[e]["cmd_vs_tip_yaw"]) > 1]
            aim = [abs(R[e]["grasp"]["before"]["yaw_dev_deg"]) for e in eps]
            lab = {"0": "0", "10": "+10°", "-10": "−10°", "align": "align (**privileged**)"}[cond]
            print(f"| {task} | {lab} | {len(eps)} | {sl} | {np.median(cvt):.1f} | {np.median(aim):.1f} |")
    if model != "baseline_lr1e5":
        return
    print("\n### Success with the pre-grasp aligned to the object (privileged), full episodes\n")
    print("| task | `none` (comp_eval, same harness) | pre-grasp `align` (**privileged**) | Δ (wins/losses, McNemar p) | release correction (IC.2, **privileged**) |")
    print("|---|---|---|---|---|")
    for task in TASKS:
        A = load(f"pre_align_{task}.jsonl")
        N = {r["episode"]: r for r in map(json.loads, open(f"eval_logs/comp/none_{task}.jsonl"))}
        Rl = {r["episode"]: r for r in map(json.loads, open(f"eval_logs/comp/release_{task}.jsonl"))}
        if A is None:
            continue
        eps = sorted(set(A) & set(N))
        a = [A[e]["success"] for e in eps]; b = [N[e]["success"] for e in eps]
        w = sum(x and not y for x, y in zip(a, b)); l = sum(y and not x for x, y in zip(a, b))
        p = binomtest(w, w + l, 0.5).pvalue if w + l else 1.0
        lo, hi = wilson(sum(a), len(eps))
        print(f"| {task} | {sum(b)}/{len(eps)} | {sum(a)}/{len(eps)} ({lo:.0f}–{hi:.0f}) | {100 * (sum(a) - sum(b)) / len(eps):+.0f} "
              f"({w}/{l}, {p:.2g}) | {sum(Rl[e]['success'] for e in eps)}/{len(eps)} |")
        objs = sorted({A[e]["object"] for e in eps})
        if len(objs) > 1:
            for o in objs:
                es = [e for e in eps if A[e]["object"] == o]
                print(f"| – {o} | {sum(N[e]['success'] for e in es)}/{len(es)} | {sum(A[e]['success'] for e in es)}/{len(es)} | | "
                      f"{sum(Rl[e]['success'] for e in es)}/{len(es)} |")


if __name__ == "__main__":
    w = sys.argv[1] if len(sys.argv) > 1 else "AB"
    if "A" in w:
        summary_a()
    if "B" in w:
        summary_b()
    if "DART" in w:
        summary_b(D + "/dart_lr1e5", "dart_lr1e5")
