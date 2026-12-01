"""DART-style pre-grasp perturbations for the training demos.

For each training demo (exact scene via its stored random seed), the arm is moved to the demo's pre-grasp pose
rotated by delta about the gripper's own z axis (tip position unchanged), and the four cameras are rendered
exactly as in generate_demos.py. The result is an alternative for frame 1 of the packaged episode (robot at the
pre-grasp, label = the demo's true grasp pose): the images, the current gripper pose, and the 2-point training
trajectory [perturbed current pose -> true grasp]. The labels are untouched, so the model learns to rotate to
the true grasp yaw when it sees a misaligned gripper. Written to <out>/<task>+<var>/ep<i>.dat as
{"alts": [{"delta", "state", "grip", "traj"}, ...]}; main_partzoom.py --dart_dir/--dart_p swaps them in.

Alternatives are rejected if planning fails, the tip misses the commanded pose (> 3 mm or > 1 deg), or any
object to be grasped moved (> 2 mm or > 2 deg) on the way (collision checking is off, as in evaluation).
--check renders delta = 0 for a few demos and compares with the packaged frame 1 (reproduction check).
usage: python partzoom/dart_gen.py --task insert_onto_square_peg [--k 2] [--check 3]
"""
import argparse
import glob
import pickle
import sys
from pathlib import Path

import blosc
import einops
import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pyrep.errors import IKError, ConfigurationPathError  # noqa
from pyrep.objects.object import Object  # noqa
from rlbench.action_modes.action_mode import MoveArmThenGripper  # noqa
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning  # noqa
from rlbench.action_modes.gripper_action_modes import Discrete  # noqa
from rlbench.backend.exceptions import InvalidActionError  # noqa
from rlbench.demo import Demo  # noqa
from rlbench.environment import Environment  # noqa
from utils.utils_with_rlbench import task_file_to_task_class  # noqa
from partzoom.generate_demos import make_obs_config, obs_state, obs_action, CAMERAS  # noqa
from partzoom.regions import install_region_hook, SHAPE_NAMES  # noqa

MAXD = {'square_ring': 25, 'cube': 25, 'triangular_prism': 25, 'moon': 25, 'star': 15, 'cylinder': 0}


def rot_angle(Ra, Rb):
    return float(np.degrees(Rot.from_matrix(Ra.T @ Rb).magnitude()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--min_delta", type=float, default=3.0)
    p.add_argument("--data", default="data/partzoom")
    p.add_argument("--out", default="data/partzoom/dart")
    p.add_argument("--check", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--collision", type=int, default=0, help="plan around objects (1) or not (0)")
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    env = Environment(action_mode=MoveArmThenGripper(EndEffectorPoseViaPlanning(collision_checking=bool(a.collision)), Discrete()),
                      obs_config=make_obs_config([256, 256], True), headless=True)
    env.launch()
    cur = {"var": 0}
    install_region_hook(env, lambda: a.task, lambda: cur["var"])
    task = env.get_task(task_file_to_task_class(a.task))
    tip = env._robot.arm.get_tip()
    files = sorted(glob.glob(f"{a.data}/packaged/train/{a.task}+*/ep*.dat"), key=lambda f: int(Path(f).stem[2:]))
    if a.check:
        files = files[:a.check]
    if a.limit:
        files = files[:a.limit]
    stats = {"ok": 0, "plan": 0, "miss": 0, "moved": 0, "skip": 0}
    for f in files:
        var = int(f.split("+")[-1].split("/")[0]); epi = int(Path(f).stem[2:])
        name = 'square_ring' if a.task == 'insert_onto_square_peg' else SHAPE_NAMES[var]
        out = Path(a.out) / f"{a.task}+{var}" / f"ep{epi}.dat"
        if MAXD[name] == 0 and not a.check:
            stats["skip"] += 1
            continue
        if out.exists() and not a.check:
            continue
        seed = pickle.load(open(f"{a.data}/seeds/train/{a.task}/ep{epi}.pkl", "rb"))
        assert seed["variation"] == var
        ep = pickle.loads(blosc.decompress(open(f, "rb").read()))
        pre = ep[2][0][0].numpy()            # target of frame 0 = pre-grasp pose (xyz, quat xyzw, open)
        assert pre[7] > 0.5 and torch.allclose(ep[4][1][0], ep[2][0][0])
        grasp_end = ep[5][1][-1]
        rng = np.random.RandomState(a.seed * 100000 + epi * 10 + (0 if a.task.startswith("insert") else 1))
        if a.check:
            deltas = [0.0]
        else:
            mags = rng.uniform(a.min_delta, MAXD[name], size=a.k)
            signs = np.where(np.arange(a.k) % 2 == 0, 1, -1) * rng.choice([-1, 1])
            deltas = list(mags * signs)
        # only the object to be grasped must stay put (the label is its demo grasp); other shapes can move
        # under the scene's own dynamics after reset (the sorter's cylinder rolls), which leaves a valid scene
        objs = [Object.get_object(name)]
        alts = []
        for d in deltas:
            task.set_variation(var); cur["var"] = var
            _, obs0 = task.reset_to_demo(Demo([], random_seed=seed["random_seed"]))
            before = [o.get_matrix() for o in objs]
            R = Rot.from_quat(pre[3:7]) * Rot.from_euler("z", d, degrees=True)
            act = np.concatenate([pre[:3], R.as_quat(), [1.0]])
            try:
                obs, _, _ = task.step(act)
            except (IKError, ConfigurationPathError, InvalidActionError) as e:
                print(f"ep{epi} d={d:+.1f}: planning {type(e).__name__}", flush=True)
                stats["plan"] += 1
                continue
            T = tip.get_matrix()
            perr = np.linalg.norm(T[:3, 3] - pre[:3]) * 1000; rerr = rot_angle(T[:3, :3], R.as_matrix())
            mv = {o.get_name(): (np.linalg.norm(o.get_matrix()[:3, 3] - b[:3, 3]) * 1000,
                                 rot_angle(o.get_matrix()[:3, :3], b[:3, :3])) for o, b in zip(objs, before)}
            moved = max(max(v) for v in mv.values())
            if perr > 3 or rerr > 1:
                print(f"ep{epi} d={d:+.1f}: tip miss {perr:.1f} mm {rerr:.2f} deg", flush=True)
                stats["miss"] += 1
                continue
            if moved > 2:
                print(f"ep{epi} d={d:+.1f}: object moved " + ", ".join(f"{k} {v[0]:.1f} mm {v[1]:.1f} deg" for k, v in mv.items() if max(v) > 2), flush=True)
                stats["moved"] += 1
                continue
            st = einops.rearrange(obs_state(obs).unsqueeze(0), "t (m n ch) h w -> t n m ch h w",
                                  ch=3, n=len(CAMERAS), m=2)[0].numpy().astype(np.float32)
            g = obs_action(obs).unsqueeze(0)
            if a.check:
                ref = ep[1][1]
                diff = {c: (float(np.abs(st[i, 0] - ref[i, 0]).mean()), float(np.abs(st[i, 1] - ref[i, 1]).mean()))
                        for i, c in enumerate(CAMERAS)}
                f0 = einops.rearrange(obs_state(obs0).unsqueeze(0), "t (m n ch) h w -> t n m ch h w",
                                      ch=3, n=len(CAMERAS), m=2)[0].numpy()
                d0 = {c: float(np.abs(f0[i, 1] - ep[1][0][i, 1]).mean()) for i, c in enumerate(CAMERAS)}
                print(f"CHECK ep{epi} {name}: frame0 pcd |diff| {d0}; frame1 (rgb, pcd) |diff| {diff}; "
                      f"tip err {perr:.2f} mm {rerr:.2f} deg; grip {g[0, :7].numpy().round(3)} vs demo {ep[4][1][0, :7].numpy().round(3)}",
                      flush=True)
                continue
            alts.append({"delta": float(d), "state": st, "grip": g,
                         "traj": torch.stack([g[0], grasp_end])})
            stats["ok"] += 1
        if alts and not a.check:
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "wb") as fo:
                fo.write(blosc.compress(pickle.dumps({"alts": alts, "object": name})))
            print(f"{a.task} ep{epi} var{var} {name}: deltas {[round(x['delta'], 1) for x in alts]}  {stats}", flush=True)
    print("DONE", stats, flush=True)
    env.shutdown()


if __name__ == "__main__":
    main()
