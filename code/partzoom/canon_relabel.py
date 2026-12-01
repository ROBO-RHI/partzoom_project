"""Round 7: canonical grasp labels (option (a) of results/diag2/label_symmetry.md).

Builds a relabelled copy of the packaged train/val data in which the approach, grasp and lift targets of
every insert-peg and sort-shape demo are moved to ONE fixed object-symmetric mode: the symmetric copy of the
demo grasp (object frame turned by k*P about its own vertical axis, P = the object's visual symmetry) whose
tip yaw is nearest a fixed world reference yaw. Transport and release targets are unchanged (the object is
then held turned by k*P, a symmetry, so it still fits). Inputs (images, point clouds, the gripper-pose
history, field 4) are NOT changed: they record what happened in the demo. Only targets change:
  field 2  next-keypose action                   (the training target)
  field 5  dense trajectory, LAST row only        (= field 2; with interpolation_length 2 the model uses
                                                   only its endpoints, and the first row is the unchanged
                                                   gripper pose)
Sort variation 1 ep28 (the gripper never closes) is dropped. Slide-block episodes are symlinked unchanged.

The relabel uses the labels only, no scene: the grasp label is the object-attached grasp point, so the
object origin is T_grasp @ inv(T_grasp_in_object), with T_grasp_in_object the per-shape constant measured
on the train scenes (results/diag2/label_symmetry.md). That makes it correct for the 8 reset-mismatch demos.

usage (from code/): python partzoom/canon_relabel.py --src data/partzoom/packaged --dst ~/work/from_harsh/data/packaged_canon
"""
import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import blosc
import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from partzoom.diag2_expert import M  # noqa

SHAPES = ["cube", "cylinder", "triangular_prism", "star", "moon"]
VIS = {"square_ring": 90.0, "cube": 90.0, "triangular_prism": 120.0, "star": 72.0, "moon": None, "cylinder": None}
# grasp-label (tip) pose in the object frame, measured on the train scenes: xyz (m), yaw of the tip x axis (deg)
T_GO = {"square_ring": ((0.0, 0.0, -0.0015), 90.0), "cube": ((-0.0001, 0.0, 0.0035), 180.0),
        "triangular_prism": ((-0.0042, -0.0071, 0.0036), 120.0), "star": ((-0.0002, -0.0001, 0.0036), -143.0),
        "moon": ((0.0, 0.0001, -0.0016), 4.7), "cylinder": ((0.0, 0.0, 0.004), 0.0)}
DROP = {("place_shape_in_shape_sorter", 1, 28)}


def yaw(T):
    return float(np.degrees(np.arctan2(T[1, 0], T[0, 0])))


def wrap(a, p=360.0):
    return float((a + p / 2) % p - p / 2)


def obj_origin_xy(Tg, obj):
    """object origin from the grasp label: rotate the in-object offset by the object's world yaw."""
    off, gyaw = T_GO[obj]
    psi = np.radians(yaw(Tg) - gyaw)                     # object yaw implied by the label
    c, s = np.cos(psi), np.sin(psi)
    return Tg[:2, 3] - np.array([c * off[0] - s * off[1], s * off[0] + c * off[1]])


def rot_about(T, xy, deg):
    """turn pose T about the vertical axis through xy by deg"""
    a = np.radians(deg); c, s = np.cos(a), np.sin(a)
    R = np.eye(4); R[:2, :2] = [[c, -s], [s, c]]
    Tr = np.eye(4); Tr[:2, 3] = xy
    Ti = np.eye(4); Ti[:2, 3] = -np.asarray(xy)
    return Tr @ R @ Ti @ T


def to_vec(T, q_ref, grip):
    q = Rot.from_matrix(T[:3, :3]).as_quat()
    if np.dot(q, q_ref) < 0:                             # keep the original sign convention
        q = -q
    return np.concatenate([T[:3, 3], q, [grip]]).astype(np.float32)


def phases(A):
    """indices of approach, grasp, lift (lift = the closed keypose straight above the grasp, if any)"""
    ig = next((i for i, a in enumerate(A) if a[7] < 0.5), None)
    if ig is None:
        return None
    out = {"grasp": ig}
    if ig > 0 and A[ig - 1][7] > 0.5:
        out["approach"] = ig - 1
    if ig + 1 < len(A) and A[ig + 1][7] < 0.5 and np.linalg.norm(A[ig + 1][:2] - A[ig][:2]) < 0.005:
        out["lift"] = ig + 1
    return out


def ref_yaw(src):
    """reference: peak of the train grasp tip-yaw histogram (10 deg bins, smoothed over +-15 deg)"""
    ys = []
    for task in ["insert_onto_square_peg", "place_shape_in_shape_sorter"]:
        for f in Path(src, "train").glob(f"{task}+*/ep*.dat"):
            A = [np.asarray(a, float).ravel() for a in pickle.loads(blosc.decompress(f.read_bytes()))[2]]
            p = phases(A)
            if p:
                ys.append(yaw(M(A[p["grasp"]][:7])))
    h, _ = np.histogram(ys, bins=36, range=(-180, 180))
    sm = h + np.roll(h, 1) + np.roll(h, -1)
    return float(-180 + 10 * int(np.argmax(sm)) + 5), h.tolist(), sm.tolist()


def relabel(d, obj, ref):
    A = [np.asarray(a, float).ravel() for a in d[2]]
    p = phases(A)
    P = VIS[obj]
    info = {"phases": p, "k": 0, "dyaw": 0.0, "dxy_mm": 0.0}
    if p is None or P is None:
        return d, info
    Tg = M(A[p["grasp"]][:7]); xy = obj_origin_xy(Tg, obj)
    n = int(round(360 / P))
    k = min(range(n), key=lambda k: abs(wrap(yaw(Tg) + k * P - ref)))
    info.update(k=k, dyaw=wrap(k * P), ref=ref)
    if k == 0:
        return d, info
    for name, i in p.items():
        T = rot_about(M(A[i][:7]), xy, k * P)
        v = to_vec(T, A[i][3:7], A[i][7])
        info[f"dxy_mm_{name}"] = float(np.linalg.norm(T[:2, 3] - M(A[i][:7])[:2, 3]) * 1000)
        d[2][i] = torch.from_numpy(v).reshape(1, 8).to(d[2][i].dtype)
        tr = d[5][i]
        tr = tr.clone() if torch.is_tensor(tr) else torch.as_tensor(np.array(tr))
        tr[-1] = torch.from_numpy(v).to(tr.dtype)
        d[5][i] = tr
    info["dxy_mm"] = info.get("dxy_mm_grasp", 0.0)
    return d, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/partzoom/packaged")
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    ref, hist, sm = ref_yaw(a.src)
    print(f"reference tip yaw {ref:+.1f} deg; 10-deg histogram {hist}")
    man = {"reference_yaw_deg": ref, "grasp_yaw_hist_10deg": hist, "hist_smoothed": sm, "episodes": []}
    for split in ["train", "val"]:
        for vdir in sorted(Path(a.src, split).iterdir()):
            task, var = vdir.name.split("+"); var = int(var)
            out = Path(a.dst, split, vdir.name)
            if task == "slide_block_to_color_target":
                out.parent.mkdir(parents=True, exist_ok=True)
                if not out.exists():
                    os.symlink(os.path.realpath(vdir), out)
                continue
            out.mkdir(parents=True, exist_ok=True)
            obj = "square_ring" if task.startswith("insert") else SHAPES[var]
            for f in sorted(vdir.glob("ep*.dat")):
                ep = int(f.stem[2:])
                if (task, var, ep) in DROP:
                    man["episodes"].append({"split": split, "task": task, "variation": var, "episode": ep, "dropped": True})
                    continue
                d = pickle.loads(blosc.decompress(f.read_bytes()))
                d, info = relabel(d, obj, ref)
                (out / f.name).write_bytes(blosc.compress(pickle.dumps(d)))
                man["episodes"].append({"split": split, "task": task, "variation": var, "episode": ep, "object": obj, **info})
    json.dump(man, open(Path(a.dst, "manifest.json"), "w"), indent=1)
    E = [e for e in man["episodes"] if not e.get("dropped")]
    print("relabelled", sum(e["k"] != 0 for e in E), "of", len(E), "insert/sort episodes; dropped",
          sum(e.get("dropped", False) for e in man["episodes"]))


if __name__ == "__main__":
    main()
