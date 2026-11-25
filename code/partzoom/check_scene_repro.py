"""Reproducibility check of the test scenes (DATASET.md §3, "Reproducibility check").

Rebuilds test episodes exactly the way partzoom/eval_rollouts.py does
(same Environment / action mode / obs config / region hook, set_variation +
reset_to_demo(Demo([], random_seed=...))) and snapshots the pose of EVERY
object in the CoppeliaSim scene, the arm joints, region boxes and images.

  --mode A : one process: rebuild eps (pass 1), then for each ep in reverse
             order run a disturbing live demo first (moves robot + shapes,
             like a previous rollout would), then rebuild again (pass 2).
  --mode B : fresh process: rebuild eps once (cross-process check), and
             rebuild one TRAIN episode and compare against its stored
             frame-0 point cloud / regions / gripper pose (generation-time
             ground truth).
"""
import argparse
import pickle
import sys
from pathlib import Path

import blosc
import numpy as np

CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE))

from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.demo import Demo
from rlbench.environment import Environment

from utils.utils_with_rlbench import task_file_to_task_class
from partzoom.generate_demos import make_obs_config, obs_state, CAMERAS
from partzoom.regions import install_region_hook


def snapshot(env, obs):
    objs = env._pyrep.get_objects_in_tree()
    poses = {}
    for o in objs:
        n = o.get_name()
        poses[n] = np.array(o.get_pose(), dtype=np.float64)  # xyz + quat xyzw
    return {
        "poses": poses,
        "arm_joints": np.array(env._robot.arm.get_joint_positions()),
        "gripper_joints": np.array(env._robot.gripper.get_joint_positions()),
        "gripper_pose": np.array(obs.gripper_pose),
        "part_regions": obs.misc["part_regions"].copy(),
        "object_regions": obs.misc["object_regions"].copy(),
        "rgb": {c: getattr(obs, f"{c}_rgb").copy() for c in CAMERAS},
        "pc": {c: getattr(obs, f"{c}_point_cloud").astype(np.float32) for c in CAMERAS},
    }


RESET_DYN = [False]
WARMUP = [0, None]


def rebuild(task, cur, seed_file):
    if RELOAD[0] is not None:
        import time; t0 = time.time()
        task = RELOAD[0]()
        RELOAD[1].append(time.time() - t0)
    for _ in range(WARMUP[0]):
        w = pickle.load(open(WARMUP[1], "rb"))
        task.set_variation(w["variation"])
        task.reset_to_demo(Demo([], random_seed=w["random_seed"]))
    if RESET_DYN[0]:
        base = task._task.get_base()
        for o in [base] + base.get_objects_in_tree():
            o.reset_dynamic_object()
    info = pickle.load(open(seed_file, "rb"))
    cur["var"] = info["variation"]
    task.set_variation(info["variation"])
    _, obs = task.reset_to_demo(Demo([], random_seed=info["random_seed"]))
    return obs, info, task


RELOAD = [None, []]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["A", "B"])
    p.add_argument("--task", default="place_shape_in_shape_sorter")
    p.add_argument("--eps", default="0,1,2")
    p.add_argument("--out", required=True)
    p.add_argument("--warmup", type=int, default=0,
                   help="before each rebuild, reset K times to a fixed warm-up seed (test ep99)")
    p.add_argument("--reload_task", type=int, default=0,
                   help="call env.get_task before each rebuild (no effect: it returns the cached task)")
    p.add_argument("--reset_dyn", type=int, default=0,
                   help="call reset_dynamic_object() on the task tree before each reset")
    a = p.parse_args()
    eps = [int(e) for e in a.eps.split(",")]
    RESET_DYN[0] = bool(a.reset_dyn)
    WARMUP[0] = a.warmup
    WARMUP[1] = CODE / "data/partzoom/seeds/test" / a.task / "ep99.pkl"
    seeds = CODE / "data/partzoom/seeds"

    env = Environment(
        action_mode=MoveArmThenGripper(
            arm_action_mode=EndEffectorPoseViaPlanning(collision_checking=False),
            gripper_action_mode=Discrete()),
        obs_config=make_obs_config([256, 256], True), headless=True)
    env.launch()
    cur = {"task": a.task, "var": 0}
    install_region_hook(env, lambda: cur["task"], lambda: cur["var"])
    task = env.get_task(task_file_to_task_class(a.task))
    if a.reload_task:
        RELOAD[0] = lambda: env.get_task(task_file_to_task_class(a.task))
    res = {}

    for ep in eps:
        obs, info, task = rebuild(task, cur, seeds / "test" / a.task / f"ep{ep}.pkl")
        res[("pass1", ep)] = snapshot(env, obs)
        print(f"pass1 ep{ep} var{info['variation']} done", flush=True)

    if a.mode == "A":
        for k, ep in enumerate(reversed(eps)):
            # disturbance: a full live demo of an unrelated scene/variation
            np.random.seed(777000 + k)
            task.set_variation((k + 1) % task.variation_count())
            cur["var"] = (k + 1) % task.variation_count()
            try:
                task.get_demos(1, live_demos=True)
                print(f"disturbance {k} ok", flush=True)
            except Exception as e:  # noqa
                print(f"disturbance {k} failed: {e}", flush=True)
            obs, info, task = rebuild(task, cur, seeds / "test" / a.task / f"ep{ep}.pkl")
            res[("pass2", ep)] = snapshot(env, obs)
            print(f"pass2 ep{ep} done", flush=True)
    else:
        # generation-time ground truth: train ep0 has stored frame-0 data
        sf = seeds / "train" / a.task / "ep0.pkl"
        obs, info, task = rebuild(task, cur, sf)
        env._pyrep.step()  # scene.get_demo steps once before recording frame 0
        obs = task._scene.get_observation()
        dat = CODE / f"data/partzoom/packaged/train/{a.task}+{info['variation']}/ep0.dat"
        item = pickle.loads(blosc.decompress(open(dat, "rb").read()))
        st = obs_state(obs).reshape(2, len(CAMERAS), 3, 256, 256).numpy()  # (rgb/pc, cam, 3,H,W)
        stored = np.asarray(item[1][0])  # (ncam, 2, 3, H, W)
        res["train_check"] = {
            "variation": info["variation"],
            "pc_maxdiff": float(np.abs(stored[:, 1] - st[1]).max()),
            "pc_meandiff": float(np.abs(stored[:, 1] - st[1]).mean()),
            "rgb_maxdiff": float(np.abs(stored[:, 0] - st[0]).max()),
            "rgb_meandiff": float(np.abs(stored[:, 0] - st[0]).mean()),
            "part_regions_maxdiff": float(np.abs(item[6][0] - obs.misc["part_regions"]).max()),
            "object_regions_maxdiff": float(np.abs(item[7][0] - obs.misc["object_regions"]).max()),
            "gripper_pose_maxdiff": float(np.abs(item[4][0].numpy()[0, :7] - obs.gripper_pose).max()),
        }
        print("train_check", res["train_check"], flush=True)

    if RELOAD[1]:
        print("reload_task seconds:", np.round(RELOAD[1], 2), flush=True)
    with open(a.out, "wb") as f:
        pickle.dump(res, f)
    env.shutdown()


if __name__ == "__main__":
    main()
