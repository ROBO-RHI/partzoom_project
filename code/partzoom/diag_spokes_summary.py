"""Insert peg: where is the ring released, relative to the spokes? (output of diag_inhand.py with spoke_xyz_mm)

For every episode that reaches a release: the predicted release pose (gripper tip) relative to the target
spoke and to the nearest spoke, the release height above the spoke origin, the in-hand yaw, and the outcome.
usage: python partzoom/diag_spokes_summary.py eval_logs/diag/release_spokes_baseline_lr1e5.jsonl
"""
import json
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import mannwhitneyu

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from partzoom.diag_summary import yaw_mod  # noqa

COLORS = ['red', 'maroon', 'lime', 'green', 'blue', 'navy', 'yellow', 'cyan', 'magenta', 'silver', 'gray',
          'orange', 'olive', 'purple', 'teal', 'azure', 'violet', 'rose', 'black', 'white']


def main(path):
    rs = [json.loads(l) for l in open(path)]
    rs = [r for r in rs if "spoke_xyz_mm" in r]
    for r in rs:
        S = np.array(r["spoke_xyz_mm"]); g = np.array(r["pred_release_pose"][:3]) * 1000
        T = np.array(r["target_xyz_mm"])
        r["ti"] = int(np.argmin(np.linalg.norm(S[:, :2] - T[:2], axis=1)))
        d = np.linalg.norm(S[:, :2] - g[:2], axis=1)
        r["d_target"] = float(d[r["ti"]]); r["nearest"] = int(np.argmin(d)); r["d_nearest"] = float(d.min())
        r["h"] = float(g[2] - S[r["ti"], 2])
        r["wrong_spoke"] = r["nearest"] != r["ti"] and r["d_nearest"] < 30
    ok = [r for r in rs if r["success"]]; bad = [r for r in rs if not r["success"]]
    y0 = np.mean([yaw_mod(r["inhand_rotvec"], 4) for r in ok])
    for r in rs:
        r["yaw"] = abs(yaw_mod(r["inhand_rotvec"], 4) - y0)
    print(f"{len(rs)} episodes reached a release: {len(ok)} success, {len(bad)} failure\n")
    print("| outcome | n | release xy to target spoke (mm): median [IQR] | release height above spoke origin (mm): median [IQR] | in-hand yaw dev (deg) median | released over a wrong spoke (<30 mm) |")
    print("|---|---|---|---|---|---|")
    for name, sub in (("success", ok), ("failure", bad)):
        q = lambda k: np.percentile([r[k] for r in sub], [50, 25, 75])
        a, b = q("d_target"), q("h")
        print(f"| {name} | {len(sub)} | {a[0]:.1f} [{a[1]:.1f}–{a[2]:.1f}] | {b[0]:.1f} [{b[1]:.1f}–{b[2]:.1f}] | "
              f"{np.median([r['yaw'] for r in sub]):.1f} | {sum(r['wrong_spoke'] for r in sub)} |")
    for k in ("d_target", "h", "yaw"):
        print(f"Mann-Whitney success vs failure on {k}: p = {mannwhitneyu([r[k] for r in ok], [r[k] for r in bad]).pvalue:.3g}")
    # what actually happened when the arm moved to the release pose (gripper still closed)
    rs2 = [r for r in rs if "obj_at_release_xyz_mm" in r]
    if rs2:
        for r in rs2:
            S = np.array(r["spoke_xyz_mm"]); o = np.array(r["obj_at_release_xyz_mm"])
            tip = np.array(r["tip_at_release_xyz_mm"]); g = np.array(r["pred_release_pose"][:3]) * 1000
            r["ring_xy_to_target"] = float(np.linalg.norm(o[:2] - S[r["ti"], :2]))
            r["ring_h"] = float(o[2] - S[r["ti"], 2])
            r["shortfall"] = float(tip[2] - g[2])                  # >0: arm stopped above the commanded pose
            r["tip_xy_err"] = float(np.linalg.norm(tip[:2] - g[:2]))
            r["tilt"] = r["obj_at_release_tilt_deg"]
        print("\nAt the release pose, before the gripper opens (simulator state):\n")
        print("| outcome | n | ring touching target spoke | arm stopped above commanded height (mm): median [IQR] | "
              "ring tilt (deg): median [IQR] | ring tilt > 5° | ring centre xy to spoke (mm) median | ring centre height above spoke origin (mm) median |")
        print("|---|---|---|---|---|---|---|---|")
        for name, s in (("success", True), ("failure", False)):
            sub = [r for r in rs2 if r["success"] == s]
            if not sub:
                continue
            q = lambda k: np.percentile([r[k] for r in sub], [50, 25, 75])
            a, b = q("shortfall"), q("tilt")
            touch = sum(bool(r["obj_touching_target_at_release"]) for r in sub)
            print(f"| {name} | {len(sub)} | {touch} ({100 * touch / len(sub):.0f}%) | {a[0]:.1f} [{a[1]:.1f}–{a[2]:.1f}] | "
                  f"{b[0]:.1f} [{b[1]:.1f}–{b[2]:.1f}] | {sum(r['tilt'] > 5 for r in sub)} | "
                  f"{np.median([r['ring_xy_to_target'] for r in sub]):.1f} | {np.median([r['ring_h'] for r in sub]):.1f} |")
        ok2 = [r for r in rs2 if r["success"]]; bad2 = [r for r in rs2 if not r["success"]]
        if ok2 and bad2:
            for k in ("shortfall", "tilt", "ring_xy_to_target", "ring_h", "tip_xy_err"):
                print(f"Mann-Whitney success vs failure on {k}: p = "
                      f"{mannwhitneyu([r[k] for r in ok2], [r[k] for r in bad2]).pvalue:.3g}")
        print("\n| ring tilt at release | n | success |")
        print("|---|---|---|")
        for lo, hi in ((0, 2), (2, 5), (5, 10), (10, 90)):
            sub = [r for r in rs2 if lo <= r["tilt"] < hi]
            if sub:
                print(f"| {lo}–{hi}° | {len(sub)} | {sum(r['success'] for r in sub)} ({100 * np.mean([r['success'] for r in sub]):.0f}%) |")
    print("\nFailures by release location:")
    cats = defaultdict(list)
    for r in bad:
        if r["wrong_spoke"]:
            c = "over a wrong spoke (<30 mm from it)"
        elif r["d_target"] < 10:
            c = "over the target spoke (<10 mm)"
        elif r["d_target"] < 30:
            c = "near the target spoke (10–30 mm)"
        else:
            c = "not over any spoke (>30 mm from all)"
        cats[c].append(r["episode"])
    for c, e in cats.items():
        print(f"- {c}: {len(e)} {e}")
    # outcome by release xy precision, all episodes
    print("\n| release xy to target spoke | n | success |")
    print("|---|---|---|")
    for lo, hi in ((0, 3), (3, 6), (6, 10), (10, 30), (30, 1e9)):
        sub = [r for r in rs if lo <= r["d_target"] < hi]
        if sub:
            print(f"| {lo}–{hi if hi < 1e9 else '∞'} mm | {len(sub)} | {sum(r['success'] for r in sub)} ({100 * np.mean([r['success'] for r in sub]):.0f}%) |")
    print("\n| target colour (var) | n | success | wrong-spoke releases | median release xy error (mm) |")
    print("|---|---|---|---|---|")
    byv = defaultdict(list)
    for r in rs:
        byv[r["variation"]].append(r)
    for v in sorted(byv, key=lambda v: np.mean([r["success"] for r in byv[v]])):
        sub = byv[v]
        print(f"| {COLORS[v]} ({v}) | {len(sub)} | {sum(r['success'] for r in sub)} | {sum(r['wrong_spoke'] for r in sub)} | "
              f"{np.median([r['d_target'] for r in sub]):.1f} |")


if __name__ == "__main__":
    main(sys.argv[1])
