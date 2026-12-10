"""Reference in-hand object pose from the scripted expert demos.

Runs live RLBench expert demos (fresh random scenes, not the test seeds) and records the object's
pose in the gripper-tip frame on the last frame before the gripper opens after the grasp.
Writes per object: a reference rotation (the medoid demo), the mean in-hand xyz, and the spread
of the demos around it (yaw about the gripper axis modulo the object's symmetry, planar offset),
which tells how consistent the expert's grasp is.
usage: python partzoom/demo_inhand_ref.py --task insert_onto_square_peg --per_var 4 --out ref.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pyrep.objects.object import Object  # noqa
from rlbench.action_modes.action_mode import MoveArmThenGripper  # noqa
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning  # noqa
from rlbench.action_modes.gripper_action_modes import Discrete  # noqa
from rlbench.environment import Environment  # noqa
from utils.utils_with_rlbench import task_file_to_task_class  # noqa
from partzoom.generate_demos import make_obs_config  # noqa
from partzoom.regions import SHAPE_NAMES  # noqa
from partzoom.inhand import FOLD, yaw_dev  # noqa


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--per_var", type=int, default=4)
    p.add_argument("--vars", default="", help="comma-separated variations (default: all)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    env = Environment(action_mode=MoveArmThenGripper(EndEffectorPoseViaPlanning(collision_checking=False),
                                                     Discrete()),
                      obs_config=make_obs_config([64, 64], False), headless=True)
    env.launch()
    task = env.get_task(task_file_to_task_class(a.task))
    tip = env._robot.arm.get_tip()
    nvar = task.variation_count()
    vs = [int(v) for v in a.vars.split(",")] if a.vars else range(nvar)
    per_obj = {}
    for var in vs:
        name = 'square_ring' if a.task == 'insert_onto_square_peg' else SHAPE_NAMES[var]
        obj = Object.get_object(name) if a.task != 'insert_onto_square_peg' else None
        task.set_variation(var)
        for k in range(a.per_var):
            frames = []

            def cb(obs):
                o = Object.get_object(name)
                frames.append((float(obs.gripper_open), tip.get_matrix(), o.get_matrix()))
            try:
                task.get_demos(1, live_demos=True, callable_each_step=cb)
            except Exception as e:  # demo generation can fail on some layouts
                print(f"var{var} demo {k}: {type(e).__name__}", flush=True)
                continue
            g = np.array([f[0] for f in frames])
            closed = np.where(g < 0.5)[0]
            if len(closed) == 0:
                continue
            after = np.where((g[:-1] < 0.5) & (g[1:] >= 0.5))[0]
            after = after[after >= closed[0]]
            i = int(after[0]) if len(after) else int(closed[-1])
            Tg, To = frames[i][1], frames[i][2]
            H = np.linalg.inv(Tg) @ To
            per_obj.setdefault(name, []).append({"variation": var, "H": H.tolist()})
            print(f"var{var} {name} demo {k}: in-hand xyz mm {np.round(H[:3, 3] * 1000, 1)}", flush=True)
    env.shutdown()
    ref = {}
    for name, hs in per_obj.items():
        Hall = [np.array(h["H"]) for h in hs]
        med = np.median([H[:3, 3] for H in Hall], 0)
        # drop frames where the object is not seated in the gripper (e.g. a scene glitch): > 3 mm from the median
        Hs = [H for H in Hall if np.linalg.norm(H[:3, 3] - med) < 0.003]
        n = FOLD[name]
        # medoid rotation: the demo with the smallest summed symmetry-aware yaw deviation to the others
        cost = [sum(abs(yaw_dev(Hi[:3, :3], Hj[:3, :3], n)) for Hj in Hs) for Hi in Hs]
        R0 = Hs[int(np.argmin(cost))][:3, :3]
        xyz = np.mean([H[:3, 3] for H in Hs], 0)
        dyaw = [yaw_dev(H[:3, :3], R0, n) for H in Hs]
        dxy = [float(np.linalg.norm(H[:2, 3] - xyz[:2]) * 1000) for H in Hs]
        ref[name] = {"R0": R0.tolist(), "xyz": xyz.tolist(), "n_demos": len(Hs), "n_dropped": len(Hall) - len(Hs),
                     "raw_H": [h["H"] for h in hs],
                     "yaw_dev_deg": dyaw, "xy_dev_mm": dxy,
                     "yaw_dev_abs_median": float(np.median(np.abs(dyaw))),
                     "yaw_dev_abs_max": float(np.max(np.abs(dyaw))),
                     "xy_dev_median": float(np.median(dxy)), "xy_dev_max": float(np.max(dxy))}
        print(f"{name}: {len(Hs)} demos ({len(Hall) - len(Hs)} dropped); |yaw dev| median {np.median(np.abs(dyaw)):.2f} max {np.max(np.abs(dyaw)):.2f} deg; "
              f"xy dev median {np.median(dxy):.2f} max {np.max(dxy):.2f} mm; mean xyz {np.round(xyz * 1000, 2)}")
    json.dump(ref, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
