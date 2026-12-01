"""Read & Compensate: extra kf-0 scenes for the sort approach probe (no demos, no robot motion).

Resets place_shape_in_shape_sorter at a fixed variation (cube = 0, prism = 2) from fresh seeds
np.random.seed(SEED0 + i), SEED0 = 9,000,000 (the dataset splits use 1,000,000 / 2,000,000 / 3,000,000 + ep),
takes the first observation and records:
  - the box-pooled CLIP-coarse feature of `--checkpoint` (tokens in the padded object box, as the approach probe and
    eval_rollouts.py --probe_pool box), computed from the live observation exactly as in closed loop;
  - the object's true grasp-frame yaw vs top-down, mod the grasp period (GraspTracker.true_yaw_down, the quantity the
    probe predicts and that closed loop scores it against).
--check_train N: the same for the first N train scenes of each shape (reset from their stored seeds), to compare with
the packaged-demo features and labels the probe was fit on.

usage (from code/, under xvfb-run): python partzoom/rc_newscenes.py --objects cube triangular_prism --n 300 \
    --out eval_logs/partzoom/read_comp/feat/newscenes_baseline_lr1e5.npz
"""
import argparse
import json
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import torch
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.demo import Demo
from rlbench.environment import Environment

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.utils_with_rlbench import task_file_to_task_class  # noqa
from partzoom.eval_rollouts import obs_inputs  # noqa
from partzoom.generate_demos import make_obs_config  # noqa
from partzoom.grasp_metrics import GraspTracker  # noqa
from partzoom.regions import install_region_hook  # noqa
from partzoom.rc_probe import load_model  # noqa

T = "place_shape_in_shape_sorter"
VAR = {"cube": 0, "triangular_prism": 2}
SEED0 = 9_000_000


@torch.no_grad()
def main():
    from partzoom.probe_yaw import PAD, coarse_tokens, pool
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="train_logs/partzoom/baseline_lr1e5/last.pth")
    p.add_argument("--objects", nargs="+", default=["cube", "triangular_prism"])
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--start", type=int, default=0, help="seed index offset (per object block)")
    p.add_argument("--check_train", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    model = load_model(a.checkpoint)
    instructions = pickle.load(open("instructions/peract/instructions.pkl", "rb"))
    env = Environment(MoveArmThenGripper(EndEffectorPoseViaPlanning(collision_checking=False), Discrete()),
                      obs_config=make_obs_config([256, 256], True), headless=True)
    env.launch()
    cur = {"task": T, "var": 0}
    install_region_hook(env, lambda: cur["task"], lambda: cur["var"])
    task = env.get_task(task_file_to_task_class(T))
    jobs = []
    for o in a.objects:
        if a.check_train:
            eps = [e for e in range(100)
                   if pickle.load(open(f"data/partzoom/seeds/train/{T}/ep{e}.pkl", "rb"))["variation"] == VAR[o]]
            jobs += [(o, "train", e, pickle.load(open(f"data/partzoom/seeds/train/{T}/ep{e}.pkl", "rb"))["random_seed"])
                     for e in eps[:a.check_train]]
        else:
            base = SEED0 + 100_000 * VAR[o]
            for i in range(a.start, a.start + a.n):
                np.random.seed(base + i)
                jobs.append((o, "new", base + i, np.random.get_state()))
    X, meta = [], []
    for o, src, sid, state in jobs:
        cur["var"] = VAR[o]
        task.set_variation(VAR[o])
        random.seed(0)
        _, obs = task.reset_to_demo(Demo([], random_seed=state))
        tr = GraspTracker(env, T, VAR[o])
        theta = tr.true_yaw_down()
        rgb, pcd, _ = obs_inputs(obs)
        instr = list(instructions[T][VAR[o]])[0][None].cuda()
        toks, tpos = coarse_tokens(model, rgb.cuda(), pcd.cuda(), instr)
        b = torch.as_tensor(np.asarray(obs.misc["object_regions"])[0]).float().cuda()
        b = torch.stack([b[0] - PAD, b[1] + PAD])
        mu, _, n, _ = pool(toks, tpos, b, b.mean(0))
        X.append(mu.float().cpu().numpy())
        meta.append({"source": src, "seed": int(sid), "object": o, "variation": VAR[o], "period": tr.period,
                     "theta": float(theta), "n_box": int(n)})
        if len(meta) % 25 == 0 or a.check_train:
            print(len(meta), o, src, sid, f"theta={theta:+.1f}", n, flush=True)
    env.shutdown()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, box=np.stack(X))
    Path(a.out).with_suffix(".meta.json").write_text(json.dumps(meta))
    print("saved", a.out, len(meta))


if __name__ == "__main__":
    main()
