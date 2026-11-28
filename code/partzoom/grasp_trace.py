"""Separate grasp-yaw *prediction* error from the object being *disturbed* during the approach.

Runs the first steps of each test episode exactly like comp_eval.py --mode none (same seeds, model, Mover)
and records, for every step up to and including the grasp (gripper open -> closed):
  - the commanded pose (policy output)
  - the object's world pose before the step, after the arm move (gripper unchanged) and after the gripper change
From these: intended in-hand yaw = commanded tip pose vs the object *before* the move (prediction error),
and the object's own rotation during the move (disturbance). Yaw is about the gripper axis, relative to the
expert in-hand reference (demo_inhand_ref.py), modulo the object's symmetry.
usage: python partzoom/grasp_trace.py --checkpoint ... --task ... --ref ref.json --out x.jsonl
"""
import argparse
import json
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pyrep.errors import IKError, ConfigurationPathError  # noqa
from pyrep.objects.object import Object  # noqa
from rlbench.action_modes.action_mode import MoveArmThenGripper  # noqa
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning  # noqa
from rlbench.action_modes.gripper_action_modes import Discrete  # noqa
from rlbench.backend.exceptions import InvalidActionError  # noqa
from rlbench.demo import Demo  # noqa
from rlbench.environment import Environment  # noqa
from utils.utils_with_rlbench import Mover, task_file_to_task_class  # noqa
from utils.common_utils import get_gripper_loc_bounds  # noqa
from partzoom.generate_demos import make_obs_config  # noqa
from partzoom.eval_rollouts import build_model, obs_inputs  # noqa
from partzoom.regions import install_region_hook, SHAPE_NAMES  # noqa
from partzoom.inhand import FOLD, yaw_dev  # noqa
from partzoom.comp_eval import to_T  # noqa


def world_yaw(Ra, Rb, n):
    """rotation about world z taking Rb to Ra, modulo n-fold symmetry"""
    return yaw_dev(Ra, Rb, n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--episodes", default="0:100")
    p.add_argument("--ref", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    ref_all = json.load(open(a.ref))
    bounds = get_gripper_loc_bounds("tasks/18_peract_tasks_location_bounds.json", buffer=0.04, task=None)
    model = build_model(argparse.Namespace(checkpoint=a.checkpoint, token_mode="fps", zoom=0, zoom_tokens=256,
                                           rel_cap=0.5, crop_size=128, crop_margin=0.25), bounds)
    instructions = pickle.load(open("instructions/peract/instructions.pkl", "rb"))
    env = Environment(action_mode=MoveArmThenGripper(EndEffectorPoseViaPlanning(collision_checking=False),
                                                     Discrete()),
                      obs_config=make_obs_config([256, 256], True), headless=True)
    env.launch()
    cur = {"task": a.task, "var": 0}
    install_region_hook(env, lambda: cur["task"], lambda: cur["var"])
    task = env.get_task(task_file_to_task_class(a.task))
    tip = env._robot.arm.get_tip()
    e0, e1 = map(int, a.episodes.split(":"))
    out = open(a.out, "w")
    for ep in range(e0, e1):
        info = pickle.load(open(f"data/partzoom/seeds/test/{a.task}/ep{ep}.pkl", "rb"))
        var = info["variation"]; cur["var"] = var
        task.set_variation(var)
        torch.manual_seed(ep); random.seed(ep)
        _, obs = task.reset_to_demo(Demo([], random_seed=info["random_seed"]))
        instr = random.choice(list(instructions[a.task][var]))[None].cuda()
        move = Mover(task, max_tries=2)
        name = 'square_ring' if a.task == 'insert_onto_square_peg' else SHAPE_NAMES[var]
        obj = Object.get_object(name); ref = ref_all[name]; n = FOLD[name]
        R0 = np.array(ref["R0"])
        To_start = obj.get_matrix()
        rec = {"episode": ep, "variation": var, "object": name, "steps": []}
        grippers, prev_open = [], 1
        for step in range(4):
            rgb, pcd, grip = obs_inputs(obs)
            grippers.append(grip)
            hist = torch.stack(grippers[-3:])[None]
            hist = F.pad(hist, (0, 0, 3 - hist.shape[1], 0), mode='replicate')
            with torch.no_grad():
                traj = model(torch.zeros(1, 1, 8).cuda(), torch.zeros(1, 1, dtype=torch.bool).cuda(),
                             rgb.cuda(), pcd.cuda(), instr, hist[..., :7].cuda(), run_inference=True)
            action = traj[-1].cpu().numpy(); action[:, -1] = action[:, -1].round()
            grasp = prev_open == 1 and int(action[-1, -1]) == 0
            To_before = obj.get_matrix()
            Tc = to_T(action[-1, :7])
            snaps = []
            orig = task.step

            def rec_step(x, _orig=orig):
                o = _orig(x)
                snaps.append((tip.get_matrix(), obj.get_matrix()))
                return o
            task.step = rec_step
            err = None
            try:
                for act in action:
                    obs, reward, _, _ = move(act)
            except (IKError, ConfigurationPathError, InvalidActionError) as e:
                err = type(e).__name__
            finally:
                task.step = orig
            s = {"step": step + 1, "grasp": bool(grasp), "cmd": action[-1].tolist(), "err": err,
                 # intended in-hand yaw: commanded tip vs the object where it was when the policy looked
                 "intended_yaw": yaw_dev((np.linalg.inv(Tc) @ To_before)[:3, :3], R0, n),
                 "intended_xy_mm": float(np.linalg.norm((np.linalg.inv(Tc) @ To_before)[:2, 3] - np.array(ref["xyz"][:2])) * 1000),
                 # the object's own rotation / displacement during this step
                 "obj_rot_during_step": world_yaw(obj.get_matrix()[:3, :3], To_before[:3, :3], n),
                 "obj_move_during_step_mm": float(np.linalg.norm(obj.get_matrix()[:3, 3] - To_before[:3, 3]) * 1000)}
            if len(snaps) >= 1:
                Tg, To = snaps[-2] if grasp and len(snaps) >= 2 else snaps[-1]
                s["obj_rot_during_arm_move"] = world_yaw(To[:3, :3], To_before[:3, :3], n)
                s["inhand_yaw_after_arm_move"] = yaw_dev((np.linalg.inv(Tg) @ To)[:3, :3], R0, n)
                s["tip_vs_cmd_yaw"] = world_yaw(Tg[:3, :3], Tc[:3, :3], 4)
            rec["steps"].append(s)
            prev_open = int(action[-1, -1])
            if grasp:
                break
        rec["obj_rot_total_before_close"] = world_yaw(obj.get_matrix()[:3, :3], To_start[:3, :3], n)
        out.write(json.dumps(rec) + "\n"); out.flush()
        g = rec["steps"][-1]
        print(f"ep{ep} grasp={g['grasp']} step={g['step']} intended={g['intended_yaw']:.1f} "
              f"obj rot during arm move={g.get('obj_rot_during_arm_move', float('nan')):.1f} "
              f"actual={g.get('inhand_yaw_after_arm_move', float('nan')):.1f} tip-vs-cmd={g.get('tip_vs_cmd_yaw', float('nan')):.1f} "
              f"earlier obj rot={[round(x['obj_rot_during_step'], 1) for x in rec['steps'][:-1]]}", flush=True)
    env.shutdown()


if __name__ == "__main__":
    main()
