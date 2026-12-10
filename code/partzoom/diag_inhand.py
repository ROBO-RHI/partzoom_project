"""Diagnose closed-loop placement failures: in-hand object offset at release.

Replays test scenes exactly like eval_rollouts.py (same seeds) until the policy
first commands a release (closed -> open). Records, from the simulator:
  - the object's pose in the gripper frame just before the release
    (planar offset in mm, yaw about the gripper axis in degrees, modulo the
    object's symmetry), relative to the mean over successful episodes
  - where the object ends up relative to its target (peg spoke / sorter slot)
  - whether the task succeeded at that release
usage: python partzoom/diag_inhand.py --checkpoint ... --task ... --episodes 0:40 --out x.jsonl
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
from utils.utils_with_rlbench import Mover, task_file_to_task_class  # noqa
from utils.common_utils import get_gripper_loc_bounds  # noqa
from partzoom.generate_demos import make_obs_config  # noqa
from partzoom.eval_rollouts import build_model, obs_inputs  # noqa
from partzoom.regions import install_region_hook, SHAPE_NAMES, _chosen_pillar  # noqa

FOLD = {'cube': 4, 'cylinder': 0, 'triangular_prism': 3, 'star': 5, 'moon': 1, 'square_ring': 4}


def objects(task, var):
    if task == 'insert_onto_square_peg':
        return Object.get_object('square_ring'), _chosen_pillar(), 'square_ring'
    name = SHAPE_NAMES[var]
    return Object.get_object(name), Object.get_object(f'{name}_drop_point'), name


def _contact(obj, target):
    try:
        return bool(obj.check_collision(target))
    except Exception:
        return None


def pose_in(T_ref, T):
    return np.linalg.inv(T_ref) @ T


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--episodes", default="0:40")
    p.add_argument("--out", required=True)
    p.add_argument("--token_mode", default="fps")
    p.add_argument("--zoom", type=int, default=0)
    p.add_argument("--region_source", default="none")
    p.add_argument("--max_steps", type=int, default=8)
    p.add_argument("--ep_list", default="", help="comma-separated episode ids (overrides --episodes)")
    a = p.parse_args()
    bounds = get_gripper_loc_bounds("tasks/18_peract_tasks_location_bounds.json", buffer=0.04, task=None)
    model = build_model(argparse.Namespace(checkpoint=a.checkpoint, token_mode=a.token_mode, zoom=a.zoom,
                                           zoom_tokens=256, rel_cap=0.5, crop_size=128, crop_margin=0.25), bounds)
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
    eps = [int(x) for x in a.ep_list.split(",")] if a.ep_list else range(e0, e1)
    for ep in eps:
        info = pickle.load(open(f"data/partzoom/seeds/test/{a.task}/ep{ep}.pkl", "rb"))
        var = info["variation"]; cur["var"] = var
        task.set_variation(var)
        torch.manual_seed(ep); random.seed(ep)          # seed 0 convention of eval_rollouts
        _, obs = task.reset_to_demo(Demo([], random_seed=info["random_seed"]))
        instr = random.choice(list(instructions[a.task][var]))[None].cuda()
        move = Mover(task, max_tries=2)
        obj, target, oname = objects(a.task, var)
        grippers, rec = [], {"episode": ep, "variation": var, "object": oname}
        prev_open = 1
        for step in range(a.max_steps):
            rgb, pcd, grip = obs_inputs(obs)
            grippers.append(grip)
            hist = torch.stack(grippers[-3:])[None]
            hist = F.pad(hist, (0, 0, 3 - hist.shape[1], 0), mode='replicate')
            regions = None
            if a.region_source != "none":
                regions = torch.from_numpy(obs.misc["part_regions"])[None].cuda()
            with torch.no_grad():
                traj = model(torch.zeros(1, 1, 8).cuda(), torch.zeros(1, 1, dtype=torch.bool).cuda(),
                             rgb.cuda(), pcd.cuda(), instr, hist[..., :7].cuda(), run_inference=True,
                             regions=regions)
            action = traj[-1].cpu().numpy(); action[:, -1] = action[:, -1].round()
            release = prev_open == 0 and action[-1, -1] == 1
            if release:
                Tg, To = tip.get_matrix(), obj.get_matrix()
                rel = pose_in(Tg, To)
                rec["inhand_xyz_mm"] = (rel[:3, 3] * 1000).tolist()
                rec["inhand_rotvec"] = Rot.from_matrix(rel[:3, :3]).as_rotvec().tolist()
                rec["release_step"] = step + 1
                rec["pred_release_pose"] = action[-1, :7].tolist()
                rec["obj_before_release_xyz_mm"] = (To[:3, 3] * 1000).tolist()
                rec["target_xyz_mm"] = (target.get_matrix()[:3, 3] * 1000).tolist()
                if a.task == 'insert_onto_square_peg':
                    from pyrep.objects.shape import Shape
                    rec["spoke_xyz_mm"] = [(np.array(Shape('pillar%d' % i).get_position()) * 1000).tolist()
                                           for i in range(3)]
            prev_open = int(action[-1, -1])
            reward = 0.0
            snaps = []
            if release:   # Mover moves the arm (gripper unchanged) and then opens: snapshot after each task.step
                orig_step = task.step

                def rec_step(x, _orig=orig_step):
                    o = _orig(x)
                    snaps.append((tip.get_matrix(), obj.get_matrix(), _contact(obj, target)))
                    return o
                task.step = rec_step
            try:
                for act in action:
                    obs, reward, _, _ = move(act)
            except (IKError, ConfigurationPathError, InvalidActionError) as e:
                rec["planner_error"] = type(e).__name__
            finally:
                if release:
                    task.step = orig_step
            if release and snaps:
                Tg, To, touch = snaps[0]            # arm at release pose, gripper still closed
                rec["tip_at_release_xyz_mm"] = (Tg[:3, 3] * 1000).tolist()
                rec["obj_at_release_xyz_mm"] = (To[:3, 3] * 1000).tolist()
                rec["obj_at_release_tilt_deg"] = float(np.degrees(np.arccos(np.clip(abs(To[2, 2]), 0, 1))))
                rec["tip_at_release_tilt_deg"] = float(np.degrees(np.arccos(np.clip(abs(Tg[2, 2]), 0, 1))))
                rec["obj_touching_target_at_release"] = touch
                rec["inhand_at_release_xyz_mm"] = (pose_in(Tg, To)[:3, 3] * 1000).tolist()
            if release or reward == 1:
                To, Tt = obj.get_matrix(), target.get_matrix()
                rec["final_obj_minus_target_mm"] = ((To[:3, 3] - Tt[:3, 3]) * 1000).tolist()
                if a.task == 'insert_onto_square_peg':
                    from pyrep.objects.shape import Shape
                    ps = [Shape('pillar%d' % i) for i in range(3)]
                    rec["ring_to_each_spoke_mm"] = [float(np.linalg.norm((To[:2, 3] - np.array(q.get_position())[:2]) * 1000)) for q in ps]
                    rec["target_spoke_index"] = int(np.argmin([np.linalg.norm(np.array(q.get_position())[:2] - Tt[:2, 3]) for q in ps]))
                    rec["ring_z_mm"] = float(To[2, 3] * 1000)
                    rec["spoke_top_z_mm"] = float(max(q.get_position()[2] for q in ps) * 1000)
                rec["success"] = bool(reward == 1)
                break
        rec.setdefault("success", False)
        out.write(json.dumps(rec) + "\n"); out.flush()
        print(f"ep{ep} var{var} success={rec['success']} inhand={np.round(rec.get('inhand_xyz_mm', []), 1)} "
              f"final-target={np.round(rec.get('final_obj_minus_target_mm', []), 1)}", flush=True)
    env.shutdown()


if __name__ == "__main__":
    main()
