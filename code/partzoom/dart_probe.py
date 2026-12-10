"""Did the DART fine-tune learn to rotate? Probe on rotated pre-grasp views (no closed loop).

For each DART alternative (robot at the demo's pre-grasp rotated by delta about the gripper axis; label = the
demo's true grasp), the model predicts the next keypose from that view (frame 1 inputs as in training: the
alternative's images, gripper history with the alternative's current pose, fixed diffusion noise). We measure
follow = yaw(pred vs true grasp) / delta, about the gripper axis, modulo the effective symmetry of a gripper pose
(object symmetry x gripper flip). follow = 1: the grasp keeps the rotated pre-grasp yaw (copy); 0: it predicts the
true grasp. Also on the unrotated demo frame 1 (control: yaw error vs the true grasp).
  --dart_dir data/partzoom/dart      the alternatives the DART model was trained on (fit)
  --dart_dir data/partzoom/dart_val  alternatives rendered for held-out val demos (generalisation)
usage: python partzoom/dart_probe.py --checkpoint ... --dart_dir ... --split train|val --out x.json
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

NEFF = {'square_ring': 4, 'cube': 4, 'triangular_prism': 6, 'star': 10, 'moon': 2, 'cylinder': 0}


def local_yaw(Ra, Rb):
    M = Rb.T @ Ra
    return float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))


def wrap(x, n):
    p = 360.0 / n
    return (x + p / 2) % p - p / 2


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--checkpoint", required=True)
    pa.add_argument("--dart_dir", required=True)
    pa.add_argument("--split", default="train")
    pa.add_argument("--out", required=True)
    pa.add_argument("--seeds", type=int, default=2)
    pa.add_argument("--limit", type=int, default=0, help="max episodes per task (0 = all)")
    a = pa.parse_args()
    bounds = get_gripper_loc_bounds("tasks/18_peract_tasks_location_bounds.json", buffer=0.04, task=None)
    model = build_model(argparse.Namespace(checkpoint=a.checkpoint, token_mode="fps", zoom=0, zoom_tokens=256,
                                           rel_cap=0.5, crop_size=128, crop_margin=0.25), bounds)
    instructions = pickle.load(open("instructions/peract/instructions.pkl", "rb"))
    rows = []
    sides = sorted(glob.glob(f"{a.dart_dir}/*/ep*.dat"))
    if a.limit:
        per = {}
        for x in sides:
            per.setdefault(x.split("/")[-2].split("+")[0], []).append(x)
        sides = [x for v in per.values() for x in v[::max(1, len(v) // a.limit)][:a.limit]]
    for side in sides:
        tv = side.split("/")[-2]; task, var = tv.split("+"); var = int(var); epi = int(Path(side).stem[2:])
        d = pickle.loads(blosc.decompress(open(side, "rb").read()))
        ep = pickle.loads(blosc.decompress(open(f"data/partzoom/packaged/{a.split}/{tv}/{Path(side).name}", "rb").read()))
        n = NEFF[d["object"]]
        label = Rot.from_quat(ep[2][1][0, 3:7].numpy()).as_matrix()
        views = [("demo", 0.0, ep[1][1], ep[4][1][0])] + [("alt", x["delta"], x["state"], x["grip"][0]) for x in d["alts"]]
        instr_list = list(instructions[task][var])
        for kind, delta, st, grip in views:
            st = torch.as_tensor(st)[None]                       # 1, ncam, 2, 3, H, W
            rgb = (st[:, :, 0] / 2 + 0.5).cuda(); pcd = st[:, :, 1].cuda()
            hist = torch.stack([ep[4][0][0], ep[4][0][0], grip])[None, :, :7].float().cuda()
            for s in range(a.seeds):
                instr = instr_list[(epi + s) % len(instr_list)][None].cuda()
                torch.manual_seed(epi * 1000 + s)
                with torch.no_grad():
                    pred = model(torch.zeros(1, 1, 8).cuda(), torch.zeros(1, 1, dtype=torch.bool).cuda(),
                                 rgb, pcd, instr, hist, run_inference=True)[0, -1].cpu().numpy()
                err = wrap(local_yaw(Rot.from_quat(pred[3:7]).as_matrix(), label), n)
                rows.append({"task": task, "object": d["object"], "episode": epi, "kind": kind, "delta": delta,
                             "seed": s, "err_vs_label": err, "follow": err / delta if delta else None,
                             "pos_err_mm": float(np.linalg.norm(pred[:3] - ep[2][1][0, :3].numpy()) * 1000)})
    json.dump({"args": vars(a), "rows": rows}, open(a.out, "w"))
    for task in sorted({r["task"] for r in rows}):
        alt = [r["follow"] for r in rows if r["task"] == task and r["kind"] == "alt"]
        dem = [abs(r["err_vs_label"]) for r in rows if r["task"] == task and r["kind"] == "demo"]
        print(f"{task}: follow median {np.median(alt):.2f} [IQR {np.percentile(alt, 25):.2f}, {np.percentile(alt, 75):.2f}] "
              f"(n={len(alt)}); demo-frame |yaw err| median {np.median(dem):.2f} deg", flush=True)


if __name__ == "__main__":
    main()
