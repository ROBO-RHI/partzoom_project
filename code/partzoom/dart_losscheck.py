"""Diagnostic: on DART views, is the training loss lower with the true-grasp label (what DART trains) or with the
copied label (true grasp rotated by delta about the gripper axis, what the copying model predicts)?
Same noise and timesteps for both labels. usage: python partzoom/dart_losscheck.py CKPT [DART_DIR] [N]"""
import argparse
import glob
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

ck = sys.argv[1]; dd = sys.argv[2] if len(sys.argv) > 2 else "data/partzoom/dart8"; N = int(sys.argv[3]) if len(sys.argv) > 3 else 12
bounds = get_gripper_loc_bounds("tasks/18_peract_tasks_location_bounds.json", buffer=0.04, task=None)
model = build_model(argparse.Namespace(checkpoint=ck, token_mode="fps", zoom=0, zoom_tokens=256, rel_cap=0.5,
                                       crop_size=128, crop_margin=0.25), bounds)
model.eval()
instructions = pickle.load(open("instructions/peract/instructions.pkl", "rb"))
res = {"true": [], "copy": [], "demo": []}
sides = sorted(glob.glob(f"{dd}/*/ep*.dat"))
per = {}
for x in sides:
    per.setdefault(x.split("/")[-2].split("+")[0], []).append(x)
sides = [x for v in per.values() for x in v[::max(1, len(v) // N)][:N]]
for side in sides:
    tv = side.split("/")[-2]; task, var = tv.split("+")
    d = pickle.loads(blosc.decompress(open(side, "rb").read()))
    ep = pickle.loads(blosc.decompress(open(f"data/partzoom/packaged/train/{tv}/{Path(side).name}", "rb").read()))
    lab = ep[2][1][0].clone()
    instr = instructions[task][int(var)][0][None].cuda()
    for a in d["alts"][:3]:
        st = torch.as_tensor(a["state"])[None]
        rgb = (st[:, :, 0] / 2 + 0.5).cuda(); pcd = st[:, :, 1].cuda()
        hist = torch.stack([ep[4][0][0], ep[4][0][0], a["grip"][0]])[None, :, :7].float().cuda()
        cp = lab.clone()
        cp[3:7] = torch.as_tensor((Rot.from_quat(lab[3:7].numpy()) * Rot.from_euler("z", a["delta"], degrees=True)).as_quat())
        for key, L in (("true", lab), ("copy", cp)):
            ls = []
            for s in range(16):
                torch.manual_seed(s)
                with torch.no_grad():
                    ls.append(float(model(L[None, None].float().cuda(), torch.zeros(1, 1, dtype=torch.bool).cuda(),
                                          rgb, pcd, instr, hist)))
            res[key].append(np.mean(ls))
t, c = np.array(res["true"]), np.array(res["copy"])
print(f"{ck}: n={len(t)} mean loss true-label {t.mean():.4f}  copy-label {c.mean():.4f}  "
      f"share of views where true < copy: {100 * np.mean(t < c):.0f}%")
