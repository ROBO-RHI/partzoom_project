"""Summarise comp_eval.py: oracle in-hand compensation upper bound and grasp yaw aim vs slip.

usage: python partzoom/comp_summary.py <task> [dir]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, spearmanr


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def mcnemar(a, b):
    w = sum(x and not y for x, y in zip(a, b)); l = sum(y and not x for x, y in zip(a, b))
    p = binomtest(w, w + l, 0.5).pvalue if w + l else 1.0
    return w, l, p


def main(task, d="eval_logs/comp"):
    R = {}
    for m in ("none", "release", "carry"):
        f = Path(d) / f"{m}_{task}.jsonl"
        if f.exists():
            R[m] = {r["episode"]: r for r in map(json.loads, open(f))}
    eps = sorted(set.intersection(*[set(v) for v in R.values()]))
    logged = {json.loads(l)["episode"]: json.loads(l)["success"]
              for l in open(f"eval_logs/partzoom/baseline_lr1e5/{task}.jsonl")}
    print(f"## {task}: {len(eps)} paired scenes\n")
    print("| condition | privileged? | success | 95% CI | vs `none`: Δ (w/l, McNemar p) | planner errors | mean corrections/episode | median |yaw correction| (deg) |")
    print("|---|---|---|---|---|---|---|---|")
    base = [R["none"][e]["success"] for e in eps]
    lg = [logged[e] for e in eps]
    k = sum(lg); lo, hi = wilson(k, len(eps))
    w, l, p = mcnemar(lg, base)
    print(f"| logged evaluation (`baseline_lr1e5`, eval_rollouts.py) | no | {k}/{len(eps)} | {lo:.0f}–{hi:.0f} | "
          f"{100 * (k - sum(base)) / len(eps):+.0f} ({w}/{l}, {p:.2f}) | | | |")
    for m, r in R.items():
        s = [r[e]["success"] for e in eps]
        k = sum(s); lo, hi = wilson(k, len(eps))
        cmp = "–" if m == "none" else "{:+.0f} ({}/{}, {:.2g})".format(100 * (k - sum(base)) / len(eps), *mcnemar(s, base))
        pe = sum(r[e]["fail_type"].startswith("planning") for e in eps)
        nc = np.mean([len(r[e]["corrections"]) for e in eps])
        yc = [abs(c["yaw_deg"]) for e in eps for c in r[e]["corrections"]]
        print(f"| `{m}` | {'no' if m == 'none' else '**yes**'} | {k}/{len(eps)} | {lo:.0f}–{hi:.0f} | {cmp} | {pe} | {nc:.2f} | "
              f"{np.median(yc) if yc else 0:.1f} |")
    # stall at release, by condition
    print("\n| condition | episodes with a release | arm stalls > 5 mm above commanded release pose | success when stalled | success when not stalled |")
    print("|---|---|---|---|---|")
    for m, r in R.items():
        rel = [r[e] for e in eps if "release" in r[e]]
        st = [x for x in rel if x["release"]["stall_mm"] > 5]; ns = [x for x in rel if x["release"]["stall_mm"] <= 5]
        f = lambda xs: f"{sum(x['success'] for x in xs)}/{len(xs)}" if xs else "–"
        print(f"| `{m}` | {len(rel)} | {len(st)} | {f(st)} | {f(ns)} |")
    # grasp: aim vs slip (control run)
    r = R["none"]
    g = [r[e] for e in eps if "grasp" in r[e]]
    held = [x for x in g if x["grasp"]["after"]["xy_off_mm"] < 30 and "release" in x]
    aim = np.array([x["grasp"]["before"]["yaw_dev_deg"] for x in held])
    close = np.array([x["grasp"]["after"]["yaw_dev_deg"] - x["grasp"]["before"]["yaw_dev_deg"] for x in held])
    carry = np.array([x["release"]["before"]["yaw_dev_deg"] - x["grasp"]["after"]["yaw_dev_deg"] for x in held])
    tot = np.array([x["release"]["before"]["yaw_dev_deg"] for x in held])
    print(f"\n### Where the in-hand yaw comes from (`none`, {len(held)} episodes with a held grasp and a release)\n")
    print("Signed yaw of the object about the gripper axis relative to the expert grasp (mod symmetry), decomposed as "
          "aim (before the fingers close) + change while closing + change during the carry = yaw at release.\n")
    print("| component | median |value| (deg) | 90th pct |value| | share of variance of the release yaw |")
    print("|---|---|---|---|")
    for nm, v in (("grasp aim (gripper vs object before closing)", aim), ("change while the fingers close", close),
                  ("change during the carry", carry), ("total, at release", tot)):
        share = np.var(v) / np.var(tot) if np.var(tot) > 0 else float("nan")
        print(f"| {nm} | {np.median(np.abs(v)):.1f} | {np.percentile(np.abs(v), 90):.1f} | {share:.2f} |")
    if len(held) > 2 and np.std(aim) > 0:
        print(f"\nSpearman(aim, release yaw) = {spearmanr(aim, tot)[0]:.2f}")
    xy_aim = [x["grasp"]["before"]["xy_off_mm"] for x in held]
    xy_rel = [x["release"]["before"]["xy_off_mm"] for x in held]
    print(f"Planar offset from the expert grasp: before closing median {np.median(xy_aim):.1f} mm, at release {np.median(xy_rel):.1f} mm")
    print("\n| |grasp aim yaw| (control) | n | success `none` | success `release` | success `carry` |")
    print("|---|---|---|---|---|")
    for lo_, hi_ in ((0, 3), (3, 6), (6, 10), (10, 20), (20, 180)):
        es = [x["episode"] for x in held if lo_ <= abs(x["grasp"]["before"]["yaw_dev_deg"]) < hi_]
        if es:
            print(f"| {lo_}–{hi_}° | {len(es)} | " + " | ".join(
                f"{sum(R[m][e]['success'] for e in es)}" for m in ("none", "release", "carry") if m in R) + " |")
    # per object (sort shape): success, stalls and object-to-drop-point distance at release
    objs = sorted({R["none"][e]["object"] for e in eps})
    if len(objs) > 1:
        print("\n| object | condition | n | success | stalled > 5 mm (success) | median stall (mm) | "
              "object–drop point xy at release, median mm: success / fail |")
        print("|---|---|---|---|---|---|---|")
        d = lambda x: float(np.hypot(*(np.array(x["release"]["obj_xyz_mm"][:2]) - np.array(x["release"]["target_xyz_mm"][:2]))))  # noqa
        med = lambda v: f"{np.median(v):.1f}" if v else "–"  # noqa
        for o in objs:
            for m, r in R.items():
                xs = [r[e] for e in eps if r[e]["object"] == o]
                rel = [x for x in xs if "release" in x]
                st = [x for x in rel if x["release"]["stall_mm"] > 5]
                print(f"| {o} | `{m}` | {len(xs)} | {sum(x['success'] for x in xs)} | {len(st)} ({sum(x['success'] for x in st)}) | "
                      f"{med([x['release']['stall_mm'] for x in rel])} | "
                      f"{med([d(x) for x in rel if x['success']])} / {med([d(x) for x in rel if not x['success']])} |")


if __name__ == "__main__":
    main(*sys.argv[1:])
