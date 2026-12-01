"""Token sets for the offline readout comparison (rc_readout.py): cube and prism, kf 0, `baseline_lr1e5`.

For every packaged train/val sort demo of a cube or prism (kf-0 observation) and every new scene of rc_newscenes.py
(regenerated from its seed; no demo, no robot motion), store:
  box      the box-pooled mean of the CLIP-coarse tokens (the ridge probe's input; must equal the saved features)
  tokens   the coarse tokens within --radius (12 cm) of the padded object-box centre (float16), and
  rel      their positions relative to the box centre (m)
  theta    the label: grasp yaw mod the grasp period (packaged: the demo grasp; new: GraspTracker.true_yaw_down)
usage (from code/, under xvfb-run): python partzoom/rc_tokens.py --out eval_logs/partzoom/read_comp/feat/tokens_baseline_lr1e5.pkl
"""
import argparse
import glob
import json
import pickle
import random
import sys
from pathlib import Path

import blosc
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from partzoom.grasp_metrics import period_deg, target_and_ref  # noqa
from partzoom.rc_probe import load_model  # noqa

T = "place_shape_in_shape_sorter"
VAR = {"cube": 0, "triangular_prism": 2}


@torch.no_grad()
def tokset(model, rgb, pcd, instr, box_raw, radius):
    from partzoom.probe_yaw import PAD, coarse_tokens, pool
    toks, tpos = coarse_tokens(model, rgb.cuda(), pcd.cuda(), instr)
    b = torch.as_tensor(np.asarray(box_raw)).float().cuda()
    b = torch.stack([b[0] - PAD, b[1] + PAD]); c = b.mean(0)
    mu, _, n, _ = pool(toks, tpos, b, c)
    sel = (tpos - c).norm(dim=-1) <= radius
    return {"box": mu.float().cpu().numpy(), "n_box": int(n),
            "tokens": toks[sel].half().cpu().numpy(), "rel": (tpos[sel] - c).float().cpu().numpy()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="train_logs/partzoom/baseline_lr1e5/last.pth")
    p.add_argument("--radius", type=float, default=0.12)
    p.add_argument("--n_new", type=int, default=300)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    import partzoom.probe_yaw as py
    from scipy.spatial.transform import Rotation
    py.REF_DOWN = Rotation.from_euler("x", 180, degrees=True).as_matrix()
    model = load_model(a.checkpoint)
    instructions = pickle.load(open("instructions/peract/instructions.pkl", "rb"))
    out = []
    # packaged demos (same selection and labels as rc_probe.py kf0-extract)
    for split in ("train", "val"):
        for o, v in VAR.items():
            for f in sorted(glob.glob(f"data/partzoom/packaged/{split}/{T}+{v}/ep*.dat")):
                ep = pickle.loads(blosc.decompress(open(f, "rb").read()))
                grip = torch.stack([g[0] for g in ep[4]]); gt = torch.stack([x[0] for x in ep[2]]).numpy()
                kg = np.where((grip[:, 7].numpy() > 0.5) & (gt[:, 7] < 0.5))[0]
                if len(kg) == 0:
                    continue
                P = period_deg(o)
                theta = py.grasp_yaw(gt[int(kg[0]), 3:7], P)
                st = torch.as_tensor(ep[1])
                rgb = st[0:1, :, 0] / 2 + 0.5; pcd = st[0:1, :, 1]
                instr = list(instructions[T][v])[0][None].cuda()
                r = tokset(model, rgb, pcd, instr, np.array(ep[7][0])[0], a.radius)
                out.append({"source": f"packaged_{split}", "id": int(Path(f).stem[2:]), "object": o, "period": P,
                            "theta": float(theta), **r})
            print(split, o, len(out), flush=True)
    # new scenes, regenerated from their seeds
    from rlbench.action_modes.action_mode import MoveArmThenGripper
    from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
    from rlbench.action_modes.gripper_action_modes import Discrete
    from rlbench.demo import Demo
    from rlbench.environment import Environment
    from utils.utils_with_rlbench import task_file_to_task_class
    from partzoom.eval_rollouts import obs_inputs
    from partzoom.generate_demos import make_obs_config
    from partzoom.grasp_metrics import GraspTracker
    from partzoom.regions import install_region_hook
    from partzoom.rc_newscenes import SEED0
    env = Environment(MoveArmThenGripper(EndEffectorPoseViaPlanning(collision_checking=False), Discrete()),
                      obs_config=make_obs_config([256, 256], True), headless=True)
    env.launch()
    cur = {"task": T, "var": 0}
    install_region_hook(env, lambda: cur["task"], lambda: cur["var"])
    task = env.get_task(task_file_to_task_class(T))
    for o, v in VAR.items():
        base = SEED0 + 100_000 * v
        for i in range(a.n_new):
            np.random.seed(base + i); state = np.random.get_state()
            cur["var"] = v; task.set_variation(v); random.seed(0)
            _, obs = task.reset_to_demo(Demo([], random_seed=state))
            tr = GraspTracker(env, T, v)
            rgb, pcd, _ = obs_inputs(obs)
            instr = list(instructions[T][v])[0][None].cuda()
            r = tokset(model, rgb, pcd, instr, np.asarray(obs.misc["object_regions"])[0], a.radius)
            out.append({"source": "new", "id": base + i, "object": o, "period": tr.period,
                        "theta": float(tr.true_yaw_down()), **r})
            if (i + 1) % 50 == 0:
                print("new", o, i + 1, flush=True)
    env.shutdown()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(out, open(a.out, "wb"))
    print("saved", a.out, len(out), "median tokens", np.median([len(x["tokens"]) for x in out]))


if __name__ == "__main__":
    main()
