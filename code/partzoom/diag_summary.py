"""Summarise diag_inhand.py outputs: in-hand offset and landing error, success vs failure."""
import json
import sys

import numpy as np
from scipy.spatial.transform import Rotation as Rot

FOLD = {'cube': 4, 'cylinder': 0, 'triangular_prism': 3, 'star': 5, 'moon': 1, 'square_ring': 4}


def yaw_mod(rotvec, n):
    R = Rot.from_rotvec(rotvec).as_matrix()
    yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    if n == 0:
        return 0.0
    p = 360.0 / n
    return (yaw + p / 2) % p - p / 2


def main():
    for path in sys.argv[1:]:
        rs = [json.loads(l) for l in open(path)]
        rs = [r for r in rs if "inhand_xyz_mm" in r]
        print(f"\n### {path.split('/')[-1]}  ({len(rs)} episodes reached a release)\n")
        # reference = per-object mean in-hand pose over successful episodes
        ref = {}
        for o in set(r["object"] for r in rs):
            ok = [r for r in rs if r["object"] == o and r["success"]]
            if ok:
                ref[o] = (np.mean([r["inhand_xyz_mm"] for r in ok], 0),
                          np.mean([yaw_mod(r["inhand_rotvec"], FOLD[o]) for r in ok]))
        print("| object | outcome | n | in-hand planar offset vs successful grasps (mm, median) | "
              "in-hand yaw deviation (deg, median) | object-to-target xy at release (mm, median) |")
        print("|---|---|---|---|---|---|")
        for o in sorted(set(r["object"] for r in rs)):
            for succ in (True, False):
                sub = [r for r in rs if r["object"] == o and r["success"] == succ]
                if not sub or o not in ref:
                    if sub:
                        print(f"| {o} | {'success' if succ else 'failure'} | {len(sub)} | (no successful grasp to compare) | | "
                              f"{np.median([np.linalg.norm(r['final_obj_minus_target_mm'][:2]) for r in sub if 'final_obj_minus_target_mm' in r]):.1f} |")
                    continue
                mu, yaw0 = ref[o]
                off = [np.linalg.norm(np.array(r["inhand_xyz_mm"])[:2] - mu[:2]) for r in sub]
                dy = [abs(yaw_mod(r["inhand_rotvec"], FOLD[o]) - yaw0) for r in sub]
                land = [np.linalg.norm(r["final_obj_minus_target_mm"][:2]) for r in sub
                        if "final_obj_minus_target_mm" in r]
                print(f"| {o} | {'success' if succ else 'failure'} | {len(sub)} | {np.median(off):.1f} | "
                      f"{np.median(dy):.1f} | {np.median(land):.1f} |")


if __name__ == "__main__":
    main()
