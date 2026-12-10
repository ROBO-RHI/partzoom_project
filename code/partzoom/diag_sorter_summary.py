"""Sort shape: object pose at the release (diag_inhand.py output with the pre-open snapshot), per shape.

usage: python partzoom/diag_sorter_summary.py eval_logs/diag/release_baseline_lr1e5_place_shape_in_shape_sorter.jsonl
"""
import json
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import mannwhitneyu

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from partzoom.diag_summary import yaw_mod, FOLD  # noqa


def main(path):
    rs = [json.loads(l) for l in open(path)]
    nrel = sum("inhand_xyz_mm" in r for r in rs)
    rs = [r for r in rs if "obj_at_release_xyz_mm" in r]
    print(f"{len(rs)} of {nrel} releases have the pre-open snapshot; {sum(r['success'] for r in rs)} successes\n")
    for r in rs:
        o, t = np.array(r["obj_at_release_xyz_mm"]), np.array(r["target_xyz_mm"])
        r["xy_to_slot"] = float(np.linalg.norm(o[:2] - t[:2]))
        r["h_slot"] = float(o[2] - t[2])
        r["short"] = r["tip_at_release_xyz_mm"][2] - r["pred_release_pose"][2] * 1000
        r["inhand_off"] = float(np.linalg.norm(np.array(r["inhand_at_release_xyz_mm"])[:2]))
        r["dropped"] = r["inhand_off"] > 30          # not held at release (grasp failed / object fell out)
        r["yaw"] = abs(yaw_mod(r["inhand_rotvec"], FOLD[r["object"]])) if FOLD[r["object"]] else 0.0
    print("| shape | n | success | not in gripper at release | in-hand planar offset (mm), held, median | "
          "|in-hand yaw| mod symmetry (deg), held, median | shape centre xy to slot before opening (mm), held, median | "
          "arm stopped above commanded height (mm), held, median |")
    print("|---|---|---|---|---|---|---|---|")
    by = defaultdict(list)
    for r in rs:
        by[r["object"]].append(r)
    for o in sorted(by, key=lambda o: np.mean([r["success"] for r in by[o]])):
        sub = by[o]; h = [r for r in sub if not r["dropped"]]
        med = lambda k: f"{np.median([r[k] for r in h]):.1f}" if h else "–"
        print(f"| {o} | {len(sub)} | {sum(r['success'] for r in sub)} ({100 * np.mean([r['success'] for r in sub]):.0f}%) | "
              f"{sum(r['dropped'] for r in sub)} | {med('inhand_off')} | {med('yaw')} | {med('xy_to_slot')} | {med('short')} |")
    held = [r for r in rs if not r["dropped"]]
    print("\nHeld objects, success vs failure (medians):\n")
    print("| outcome | n | in-hand planar offset (mm) | shape xy to slot before opening (mm) | arm stopped above commanded height (mm) | "
          "shape height above slot point (mm) | shape tilt (deg) |")
    print("|---|---|---|---|---|---|---|")
    for name, s in (("success", True), ("failure", False)):
        sub = [r for r in held if r["success"] == s]
        print(f"| {name} | {len(sub)} | {np.median([r['inhand_off'] for r in sub]):.1f} | "
              f"{np.median([r['xy_to_slot'] for r in sub]):.1f} | {np.median([r['short'] for r in sub]):.1f} | "
              f"{np.median([r['h_slot'] for r in sub]):.1f} | {np.median([r['obj_at_release_tilt_deg'] for r in sub]):.1f} |")
    for k in ("inhand_off", "xy_to_slot", "short", "h_slot"):
        a = [r[k] for r in held if r["success"]]; b = [r[k] for r in held if not r["success"]]
        print(f"Mann-Whitney success vs failure on {k}: p = {mannwhitneyu(a, b).pvalue:.3g}")
    print("\n| shape xy to slot before opening (held) | n | success |")
    print("|---|---|---|")
    for lo, hi in ((0, 2), (2, 4), (4, 7), (7, 12), (12, 1e9)):
        sub = [r for r in held if lo <= r["xy_to_slot"] < hi]
        if sub:
            print(f"| {lo}–{hi if hi < 1e9 else '∞'} mm | {len(sub)} | {sum(r['success'] for r in sub)} "
                  f"({100 * np.mean([r['success'] for r in sub]):.0f}%) |")
    # does the policy compensate for the in-hand offset? compare the object's offset from the slot with the in-hand offset
    xs = [r for r in held]
    off_w = np.array([np.array(r["obj_at_release_xyz_mm"][:2]) - np.array(r["tip_at_release_xyz_mm"][:2]) for r in xs])
    tip_w = np.array([np.array(r["tip_at_release_xyz_mm"][:2]) - np.array(r["target_xyz_mm"][:2]) for r in xs])
    corr = np.mean([np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9) for a, b in zip(off_w, tip_w)
                    if np.linalg.norm(a) > 2])
    print(f"\nCompensation check (held, world xy): mean cosine between in-hand offset (object − tip) and tip − slot "
          f"= {corr:+.2f} over episodes with |offset| > 2 mm (−1 = the arm shifts to cancel the offset, 0 = no relation)")


if __name__ == "__main__":
    main(sys.argv[1])
