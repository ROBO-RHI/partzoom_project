"""Copying test A (offline): does the predicted yaw follow a yaw perturbation of the gripper-history input?

For every keyframe of every val demo (same inputs as offline_eval.py) the gripper-history poses are rotated by
delta about the gripper's own z axis (right-multiplied, tip position unchanged); the images and point clouds are
NOT changed (they still show the true gripper). The diffusion noise is identical across deltas, so any change of
the prediction is caused by the perturbation. Response = yaw of pred(delta) relative to pred(0) about the
predicted gripper z axis; slope = response / delta (1 = follows proprioception fully, 0 = ignores it).
--which all: rotate all 3 history entries; current: only the current gripper pose.
usage: python partzoom/copy_test_offline.py --checkpoint ... --tasks ... --out x.json
"""
import argparse
import glob
import json
import pickle
import sys
from pathlib import Path

import blosc
import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from partzoom.eval_rollouts import build_model  # noqa
from utils.common_utils import get_gripper_loc_bounds  # noqa


def local_yaw(Ra, Rb):
    """rotation (deg) about the gripper's own z axis taking Rb to Ra, wrapped to +-180"""
    M = Rb.T @ Ra
    return float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))


def rotate_hist(hist, delta, which):
    h = hist.clone().cpu().numpy()           # T, 3, 7  (xyz, quat xyzw)
    idx = [0, 1, 2] if which == "all" else [2]
    R = Rot.from_quat(h[:, idx, 3:7].reshape(-1, 4)) * Rot.from_euler("z", delta, degrees=True)
    h[:, idx, 3:7] = R.as_quat().reshape(h.shape[0], len(idx), 4)
    return torch.from_numpy(h).float().cuda()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--valset", default="data/partzoom/packaged/val")
    p.add_argument("--deltas", default="-20,-10,-5,5,10,20")
    p.add_argument("--which", nargs="+", default=["all", "current"])
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    deltas = [float(x) for x in a.deltas.split(",")]
    bounds = get_gripper_loc_bounds("tasks/18_peract_tasks_location_bounds.json", buffer=0.04, task=None)
    model = build_model(argparse.Namespace(checkpoint=a.checkpoint, token_mode="fps", zoom=0, zoom_tokens=256,
                                           rel_cap=0.5, crop_size=128, crop_margin=0.25), bounds)
    instructions = pickle.load(open("instructions/peract/instructions.pkl", "rb"))
    rows = []
    for task in a.tasks:
        for f in sorted(glob.glob(f"{a.valset}/{task}+*/ep*.dat")):
            var = int(f.split("+")[-1].split("/")[0]); epi = int(Path(f).stem[2:])
            ep = pickle.loads(blosc.decompress(open(f, "rb").read()))
            T = len(ep[0])
            st = torch.as_tensor(ep[1])
            rgb = (st[:, :, 0] / 2 + 0.5).cuda(); pcd = st[:, :, 1].cuda()
            grip = torch.stack([g[0] for g in ep[4]])
            hist = torch.stack([grip[[max(0, i - 2), max(0, i - 1), i]] for i in range(T)])[..., :7].cuda()
            gt = torch.stack([x[0] for x in ep[2]]).numpy()
            instr_list = list(instructions[task][var])
            for s in range(a.seeds):
                instr = instr_list[(epi + s) % len(instr_list)][None].expand(T, -1, -1).cuda()

                def run(h):
                    torch.manual_seed(epi * 1000 + s)           # same noise for every delta
                    with torch.no_grad():
                        return model(torch.zeros(T, 1, 8).cuda(), torch.zeros(T, 1, dtype=torch.bool).cuda(),
                                     rgb, pcd, instr, h, run_inference=True)[:, -1].cpu().numpy()
                base = run(hist)
                Rb = Rot.from_quat(base[:, 3:7]).as_matrix()
                for which in a.which:
                    for d in deltas:
                        pr = run(rotate_hist(hist, d, which))
                        Rp = Rot.from_quat(pr[:, 3:7]).as_matrix()
                        for t in range(T):
                            rows.append({"task": task, "var": var, "episode": epi, "seed": s, "kf": t, "T": T,
                                         "which": which, "delta": d, "resp_deg": local_yaw(Rp[t], Rb[t]),
                                         "pos_shift_mm": float(np.linalg.norm(pr[t, :3] - base[t, :3]) * 1000),
                                         "grip_flip": bool((pr[t, 7] >= 0.5) != (base[t, 7] >= 0.5)),
                                         "base": base[t, :8].tolist(), "gt": gt[t, :8].tolist()})
            print(f"{task} ep{epi} done ({len(rows)} rows)", flush=True)
    json.dump({"args": vars(a), "rows": rows}, open(a.out, "w"))


if __name__ == "__main__":
    main()
