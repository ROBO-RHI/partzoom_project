"""Sanity check for grasp_metrics.py: replay expert demos and measure the grasp-yaw
error at the demonstration grasp. Expect yaw error ~0, tilt ~0, xy distance ~0.

usage: xvfb-run -a python partzoom/check_grasp_metric.py --task place_shape_in_shape_sorter --eps 0:8
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.demo import Demo
from rlbench.environment import Environment

from utils.utils_with_rlbench import task_file_to_task_class
from partzoom.generate_demos import make_obs_config
from partzoom.grasp_metrics import GraspTracker


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--eps", default="0:8")
    p.add_argument("--seed_dir", default="data/partzoom/seeds/test")
    p.add_argument("--output", default=None)
    p.add_argument("--max_attempts", type=int, default=1,
                   help=">1 lets RLBench resample the scene if the demo fails (fine for this check)")
    p.add_argument("--variations", type=int, nargs="*", default=None)
    a = p.parse_args()
    env = Environment(
        action_mode=MoveArmThenGripper(EndEffectorPoseViaPlanning(collision_checking=False), Discrete()),
        obs_config=make_obs_config([256, 256], False), headless=True)
    env.launch()
    task = env.get_task(task_file_to_task_class(a.task))
    e0, e1 = [int(x) for x in a.eps.split(":")]
    rows = []
    for ep in range(e0, e1):
        info = pickle.load(open(Path(a.seed_dir) / a.task / f"ep{ep}.pkl", "rb"))
        var = info["variation"]
        if a.variations and var not in a.variations:
            continue
        task.set_variation(var)
        st = {}

        def cb(obs):
            if st["tracker"] is None:  # frame 0: scene just reset
                st["tracker"] = GraspTracker(env, a.task, var)
            else:
                st["tracker"].after_step(st["i"], st["prev_open"], obs)
            st["tracker"].before_step()
            st["prev_open"] = float(obs.gripper_open)
            st["i"] += 1

        Demo([], random_seed=info["random_seed"]).restore_state()
        ok = False
        for attempt in range(a.max_attempts):  # later attempts sample a new scene
            st.update(tracker=None, prev_open=1.0, i=0)
            try:
                task.get_demos(1, live_demos=True, callable_each_step=cb, max_attempts=1)
                ok = True
                break
            except Exception as e:  # noqa
                print(f"ep{ep} attempt {attempt}: demo failed ({e})", flush=True)
        if not ok:
            continue
        s = st["tracker"].summary()
        ev = s["first_close"]
        row = {"episode": ep, "variation": var, "object": s["object"], "period": s["period_deg"],
               "n_close": s["n_close"], **({k: ev[k] for k in ("yaw_raw_deg", "tilt_deg", "dist_xy_mm", "dz_mm", "obj_turn_since_start_deg", "obj_shift_since_start_mm")} if ev else {}),
               "yaw_err_deg": ev.get("yaw_err_deg") if ev else None}
        rows.append(row)
        print(json.dumps(row), flush=True)
    errs = [abs(r["yaw_err_deg"]) for r in rows if r.get("yaw_err_deg") is not None]
    if errs:
        print(f"SUMMARY {a.task}: n={len(errs)} |yaw_err| max={max(errs):.2f} mean={np.mean(errs):.2f} deg; "
              f"tilt max={max(r['tilt_deg'] for r in rows if 'tilt_deg' in r):.2f} deg; "
              f"xy dist max={max(r['dist_xy_mm'] for r in rows if 'dist_xy_mm' in r):.1f} mm", flush=True)
    if a.output:
        with open(a.output, "w") as f:
            json.dump(rows, f, indent=1)
    env.shutdown()


if __name__ == "__main__":
    main()
