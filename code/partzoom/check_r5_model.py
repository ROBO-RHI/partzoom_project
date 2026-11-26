"""Checks for the round-5 model changes (zoom_phase, zoom_xattn).

  save    : run one insert-peg and one sort-shape val episode through a checkpoint
            (fixed seed) and save the predictions; used to prove that the default
            path (zoom_phase=0, zoom_xattn=0) is unchanged by the edits.
  compare : same run, compare with a saved file (max abs difference).
  units   : phase rule / cross-attention token counts on a mixed open/closed batch.

usage (from code/): python partzoom/check_r5_model.py save --checkpoint CKPT --out F.npz
"""
import argparse
import glob
import pickle
import sys
from pathlib import Path

import blosc
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from partzoom.eval_rollouts import build_model  # noqa
from utils.common_utils import get_gripper_loc_bounds  # noqa

TASKS = ["insert_onto_square_peg", "place_shape_in_shape_sorter"]


def load_episode(task, valset="data/partzoom/packaged/val"):
    f = sorted(glob.glob(f"{valset}/{task}+*/ep*.dat"))[0]
    ep = pickle.loads(blosc.decompress(open(f, "rb").read()))
    T = len(ep[0])
    st = torch.as_tensor(ep[1])
    rgb = (st[:, :, 0] / 2 + 0.5).cuda()
    pcd = st[:, :, 1].cuda()
    grip = torch.stack([g[0] for g in ep[4]])
    hist = torch.stack([grip[[max(0, i - 2), max(0, i - 1), i]] for i in range(T)])[..., :7].cuda()
    regions = torch.as_tensor(np.stack(ep[6])).float().cuda()
    var = int(f.split("+")[-1].split("/")[0])
    return dict(T=T, rgb=rgb, pcd=pcd, hist=hist, regions=regions,
                gripper_open=(grip[:, 7] > 0.5).cuda(), var=var, file=f)


def run(model, ep, instructions, task, pass_open):
    instr = list(instructions[task][ep["var"]])[0][None].expand(ep["T"], -1, -1).cuda()
    torch.manual_seed(1234)
    kw = dict(regions=ep["regions"])
    if pass_open:
        kw["gripper_open"] = ep["gripper_open"]
    with torch.no_grad():
        out = model(torch.zeros(ep["T"], 1, 8).cuda(), torch.zeros(ep["T"], 1, dtype=torch.bool).cuda(),
                    ep["rgb"], ep["pcd"], instr, ep["hist"], run_inference=True, **kw)
    return out[:, -1].cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["save", "compare", "units"])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--token_mode", default="part")
    p.add_argument("--zoom", type=int, default=1)
    p.add_argument("--zoom_phase", type=int, default=0)
    p.add_argument("--zoom_xattn", type=int, default=0)
    a = p.parse_args()
    a.zoom_tokens, a.rel_cap, a.crop_size, a.crop_margin = 256, 0.5, 128, 0.25
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    bounds = get_gripper_loc_bounds("tasks/18_peract_tasks_location_bounds.json", buffer=0.04, task=None)
    model = build_model(a, bounds)
    instructions = pickle.load(open("instructions/peract/instructions.pkl", "rb"))
    new_api = a.mode == "units" or a.zoom_phase or a.zoom_xattn
    if a.mode in ("save", "compare"):
        preds = {t: run(model, load_episode(t), instructions, t, pass_open=new_api) for t in TASKS}
        if a.mode == "save":
            np.savez(a.out, **preds)
            print("saved", a.out, {t: v.shape for t, v in preds.items()})
        else:
            ref = np.load(a.out)
            for t in TASKS:
                d = np.abs(ref[t] - preds[t]).max()
                print(f"{t}: max |new - saved| = {d:.3e}  ({'IDENTICAL' if d == 0 else 'DIFFERENT'})")
        return
    # units: mixed open/closed batch from one insert episode (keyframes o o c c c)
    ep = load_episode(TASKS[0])
    print("gripper_open per keyframe:", ep["gripper_open"].tolist())
    run(model, ep, instructions, TASKS[0], pass_open=True)
    print("last_stats:", {k: round(v, 3) for k, v in model.last_stats.items()})


if __name__ == "__main__":
    main()
