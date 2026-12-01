"""Summarise the DART fine-tune: dart_lr1e5 vs its matched baseline_lr1e5 (identical recipe except the DART swap).

1. Closed-loop success on the same 100 test scenes per task (eval_rollouts.py logs), Wilson CIs, exact McNemar.
2. Closed-loop grasp yaw error on the same scenes (copying-test runs with delta = 0: object yaw in the gripper
   before the fingers close, relative to the expert grasp, modulo symmetry), paired Wilcoxon.
3. Copying-test slope (+-10 deg pre-grasp rotation) for dart_lr1e5 vs baseline_lr1e5.
4. Probe (dart_probe.py): on rotated pre-grasp views, how far the predicted grasp follows the rotation,
   on the DART training views (fit) and on views rendered for held-out val demos (generalisation).
usage: python partzoom/dart_summary.py [model, default dart_lr1e5]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon

TASKS = ["insert_onto_square_peg", "place_shape_in_shape_sorter", "slide_block_to_color_target"]
FOLD = {'cube': 4, 'cylinder': 0, 'triangular_prism': 3, 'star': 5, 'moon': 1, 'square_ring': 4}


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def mcnemar(a, b):
    w = sum(x and not y for x, y in zip(a, b)); l = sum(y and not x for x, y in zip(a, b))
    return w, l, (binomtest(w, w + l, 0.5).pvalue if w + l else 1.0)


def load(p):
    return {r["episode"]: r for r in map(json.loads, open(p))} if Path(p).exists() else None


M = sys.argv[1] if len(sys.argv) > 1 else "dart_lr1e5"


def main():
    print("## 1. Closed-loop success, 100 test scenes per task (episodes 0–99)\n")
    print(f"| task | `baseline_lr1e5` | `{M}` | Δ (wins/losses, McNemar p) |")
    print("|---|---|---|---|")
    A_all, B_all = [], []
    for t in TASKS:
        A = load(f"eval_logs/partzoom/{M}/{t}.jsonl"); B = load(f"eval_logs/partzoom/baseline_lr1e5/{t}.jsonl")
        if A is None:
            print(f"| {t} | – | (missing) | |"); continue
        eps = sorted(e for e in A if e in B and e < 100)
        a = [A[e]["success"] for e in eps]; b = [B[e]["success"] for e in eps]
        A_all += a; B_all += b
        w, l, p = mcnemar(a, b)
        la, ha = wilson(sum(a), len(eps)); lb, hb = wilson(sum(b), len(eps))
        print(f"| {t} | {sum(b)}/{len(eps)} [{lb:.0f}–{hb:.0f}] | {sum(a)}/{len(eps)} [{la:.0f}–{ha:.0f}] | "
              f"{100 * (sum(a) - sum(b)) / len(eps):+.0f} ({w}/{l}, {p:.2g}) |")
    if A_all:
        w, l, p = mcnemar(A_all, B_all)
        print(f"| **pooled** | {sum(B_all)}/{len(B_all)} | {sum(A_all)}/{len(A_all)} | "
              f"{100 * (sum(A_all) - sum(B_all)) / len(A_all):+.1f} ({w}/{l}, {p:.2g}) |")

    print("\n## 2. Closed-loop grasp yaw error (object yaw in the gripper before the fingers close, vs the expert grasp)\n")
    print("Same scenes, copying-test runs with δ = 0 (stop after the grasp). Cylinder excluded.\n")
    print(f"| task | n | `baseline_lr1e5` median abs. (°) [p90] | `{M}` median abs. (°) [p90] | share of scenes < 5°: baseline / DART | paired Wilcoxon p |")
    print("|---|---|---|---|---|---|")
    for t in TASKS[:2]:
        B = load(f"eval_logs/copy/pre_0_{t}.jsonl"); A = load(f"eval_logs/copy/{M}/pre_0_{t}.jsonl")
        if A is None:
            continue
        eps = [e for e in A if e in B and FOLD[A[e]["object"]] and "grasp" in A[e] and "grasp" in B[e]]
        a = np.abs([A[e]["grasp"]["before"]["yaw_dev_deg"] for e in eps])
        b = np.abs([B[e]["grasp"]["before"]["yaw_dev_deg"] for e in eps])
        p = wilcoxon(a, b).pvalue if len(eps) > 5 else float("nan")
        print(f"| {t} | {len(eps)} | {np.median(b):.1f} [{np.percentile(b, 90):.1f}] | {np.median(a):.1f} [{np.percentile(a, 90):.1f}] | "
              f"{100 * np.mean(b < 5):.0f}% / {100 * np.mean(a < 5):.0f}% | {p:.2g} |")
        objs = sorted({A[e]["object"] for e in eps})
        if len(objs) > 1:
            for o in objs:
                es = [e for e in eps if A[e]["object"] == o]
                aa = np.abs([A[e]["grasp"]["before"]["yaw_dev_deg"] for e in es])
                bb = np.abs([B[e]["grasp"]["before"]["yaw_dev_deg"] for e in es])
                print(f"| – {o} | {len(es)} | {np.median(bb):.1f} | {np.median(aa):.1f} | "
                      f"{100 * np.mean(bb < 5):.0f}% / {100 * np.mean(aa < 5):.0f}% | |")

    print("\n## 3. Copying test: share of a ±10° pre-grasp rotation kept by the grasp (median slope [IQR])\n")
    print(f"| task | δ | `baseline_lr1e5` | `{M}` |")
    print("|---|---|---|---|")
    for t in TASKS[:2]:
        for d in ("10", "-10"):
            cells = []
            for base_dir in ("eval_logs/copy", f"eval_logs/copy/{M}"):
                B0 = load(f"{base_dir}/pre_0_{t}.jsonl"); R = load(f"{base_dir}/pre_{d}_{t}.jsonl")
                if B0 is None or R is None:
                    cells.append("–"); continue
                s = []
                for e, r in R.items():
                    if e in B0 and FOLD[r["object"]] and "grasp" in r and "grasp" in B0[e] and "pre" in r:
                        per = 360.0 / FOLD[r["object"]]
                        x = r["grasp"]["before"]["yaw_dev_deg"] - B0[e]["grasp"]["before"]["yaw_dev_deg"]
                        s.append(((x + per / 2) % per - per / 2) / -r["pre"]["delta"])
                cells.append(f"{np.median(s):.2f} [{np.percentile(s, 25):.2f}, {np.percentile(s, 75):.2f}]")
            print(f"| {t} | {'+' if d == '10' else '−'}10° | {cells[0]} | {cells[1]} |")

    print("\n## 4. Probe: rotated pre-grasp views, single prediction (no closed loop)\n")
    print("follow = predicted grasp yaw error (vs the demo's true grasp) / rotation δ. 1 = keeps the rotated yaw (copy), "
          "0 = predicts the true grasp. 'rotates back' = share of views with follow < 0.5. Control = unrotated demo frame.\n")
    print("| task | views | model | n | follow median [IQR] | rotates back (follow < 0.5) | control: abs. yaw error on demo frame, median (°) |")
    print("|---|---|---|---|---|---|---|")
    for t in TASKS[:2]:
        for sp, lab in (("train", "DART training views"), ("val", "held-out val views")):
            for m in ("baseline_lr1e5", "dart_lr1e5"):
                f = Path(f"eval_logs/dart_probe/{m}_{sp}.json")
                if not f.exists():
                    continue
                rows = [r for r in json.load(open(f))["rows"] if r["task"] == t]
                fo = np.array([r["follow"] for r in rows if r["kind"] == "alt"])
                de = np.abs([r["err_vs_label"] for r in rows if r["kind"] == "demo"])
                print(f"| {t} | {lab} | `{m}` | {len(fo)} | {np.median(fo):.2f} [{np.percentile(fo, 25):.2f}, {np.percentile(fo, 75):.2f}] | "
                      f"{100 * np.mean(fo < 0.5):.0f}% | {np.median(de):.2f} |")


if __name__ == "__main__":
    main()
