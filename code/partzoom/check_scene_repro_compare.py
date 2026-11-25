"""Compare snapshots written by check_scene_repro.py: python partzoom/check_scene_repro_compare.py A.pkl B.pkl"""
import pickle
import sys

import numpy as np

A = pickle.load(open(sys.argv[1], "rb"))
B = pickle.load(open(sys.argv[2], "rb"))


def qang(q1, q2):
    d = abs(float(np.dot(q1 / np.linalg.norm(q1), q2 / np.linalg.norm(q2))))
    return np.degrees(2 * np.arccos(min(1.0, d)))


def cmp(s1, s2):
    names = sorted(set(s1["poses"]) & set(s2["poses"]))
    only = set(s1["poses"]) ^ set(s2["poses"])
    dpos = {n: np.linalg.norm(s1["poses"][n][:3] - s2["poses"][n][:3]) for n in names}
    dang = {n: qang(s1["poses"][n][3:], s2["poses"][n][3:]) for n in names}
    wp, wa = max(dpos, key=dpos.get), max(dang, key=dang.get)
    out = {
        "n_objects": len(names), "name_mismatch": len(only),
        "n_exact": sum(np.array_equal(s1["poses"][n], s2["poses"][n]) for n in names),
        "max_pos_m": (dpos[wp], wp), "max_rot_deg": (dang[wa], wa),
        "arm_joints": float(np.abs(s1["arm_joints"] - s2["arm_joints"]).max()),
        "gripper_joints": float(np.abs(s1["gripper_joints"] - s2["gripper_joints"]).max()),
        "regions": float(max(np.abs(s1["part_regions"] - s2["part_regions"]).max(),
                             np.abs(s1["object_regions"] - s2["object_regions"]).max())),
        "rgb_px_diff": int(sum((s1["rgb"][c] != s2["rgb"][c]).any(-1).sum() for c in s1["rgb"])),
        "pc_max": float(max(np.abs(s1["pc"][c] - s2["pc"][c]).max() for c in s1["pc"])),
    }
    return out


eps = sorted({k[1] for k in A if isinstance(k, tuple)})
for ep in eps:
    a1, a2, b1 = A[("pass1", ep)], A.get(("pass2", ep)), B[("pass1", ep)]
    for label, x, y in [("A1 vs A2 (same proc, after disturbing demo)", a1, a2),
                        ("A1 vs B (fresh process)", a1, b1)]:
        if y is None:
            continue
        r = cmp(x, y)
        print(f"ep{ep} {label}:")
        for k, v in r.items():
            print(f"    {k}: {v}")
# sanity: different episodes really differ
r = cmp(A[("pass1", eps[0])], A[("pass1", eps[1])])
print("control ep%d vs ep%d: max_pos_m" % (eps[0], eps[1]), r["max_pos_m"], "max_rot_deg", r["max_rot_deg"])
for s in ["cube", "cylinder", "triangular_prism", "star", "moon", "shape_sorter"]:
    print(f"  {s} pose ep{eps[0]}:", np.round(A[('pass1', eps[0])]['poses'][s], 4))
print("train_check:", B.get("train_check"))
