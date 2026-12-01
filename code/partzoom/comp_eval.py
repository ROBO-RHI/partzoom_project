"""Oracle in-hand compensation (upper bound) + grasp diagnostics, in full closed-loop episodes.

Same episodes, seeds, model call and Mover as eval_rollouts.py (max 12 steps, max_tries 2).
--mode none     : the plain policy (control, same harness)
--mode release  : PRIVILEGED. At the release step (gripper closed -> open) the commanded gripper pose is
                  changed so that the *object* ends where it would be if it sat in the gripper like in the
                  expert demos: T_new = T_cmd @ H0 @ H^-1, where H is the object's measured in-hand pose
                  (simulator) and H0 is H with its yaw about the gripper axis (mod symmetry) and planar
                  offset replaced by the expert reference (demo_inhand_ref.py). Height and tilt are kept.
--mode carry    : PRIVILEGED. The same correction on every step on which the object is held.
--pre_delta D   : copying test B. On the first step, if it is a pre-grasp (gripper stays open), the commanded pose is
                  rotated by D degrees about the gripper's own z axis before it is executed. 'align' (PRIVILEGED)
                  rotates by the measured pre-grasp yaw error, so the pre-grasp is aligned with the object
                  (expert in-hand reference, modulo symmetry). Combine with --max_steps 2 to stop after the grasp.
Also records, for the first grasp, the object's pose in the gripper frame after the arm reached the grasp
pose but before the fingers closed (aim) and right after they closed (slip during closing), and for the
first release, the pose before the gripper opens and whether the arm stalled above its commanded pose.
usage: python partzoom/comp_eval.py --checkpoint ... --task ... --mode release --ref ref.json --out x.jsonl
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
from partzoom.inhand import FOLD, yaw_dev, corrected_inhand, rz  # noqa


def to_T(p):
    T = np.eye(4)
    T[:3, :3] = Rot.from_quat(p[3:7]).as_matrix()
    T[:3, 3] = p[:3]
    return T


def from_T(T, q_like):
    q = Rot.from_matrix(T[:3, :3]).as_quat()
    if np.dot(q, q_like) < 0:
        q = -q
    return np.concatenate([T[:3, 3], q])


def local_yaw(Ra, Rb):
    """rotation (deg) about the gripper's own z axis taking Rb to Ra, wrapped to +-180"""
    M = Rb.T @ Ra
    return float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))


def inhand_stats(H, ref, n):
    return {"yaw_dev_deg": yaw_dev(H[:3, :3], np.array(ref["R0"]), n),
            "xy_off_mm": float(np.linalg.norm(H[:2, 3] - np.array(ref["xyz"][:2])) * 1000),
            "xyz_mm": (H[:3, 3] * 1000).tolist()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--episodes", default="0:100")
    p.add_argument("--mode", choices=["none", "release", "carry"], required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max_steps", type=int, default=12)
    p.add_argument("--max_tries", type=int, default=2)
    p.add_argument("--pre_delta", default="", help="degrees, or 'align' (privileged); empty = off")
    # model variant (defaults = the FPS baseline, as before): part-aware sampling / zoom read the oracle part
    # regions from the live simulator exactly as eval_rollouts.py does; c2f needs no regions
    p.add_argument("--token_mode", default="fps")
    p.add_argument("--zoom", type=int, default=0)
    p.add_argument("--region_source", default="none", choices=["none", "part", "object"])
    p.add_argument("--c2f", type=int, default=0)
    p.add_argument("--c2f_half", type=float, default=0.06)
    p.add_argument("--c2f_passes", type=int, default=2)
    a = p.parse_args()
    ref_all = json.load(open(a.ref))
    bounds = get_gripper_loc_bounds("tasks/18_peract_tasks_location_bounds.json", buffer=0.04, task=None)
    model = build_model(argparse.Namespace(checkpoint=a.checkpoint, token_mode=a.token_mode, zoom=a.zoom,
                                           zoom_tokens=256, rel_cap=0.5, crop_size=128, crop_margin=0.25,
                                           c2f=a.c2f, c2f_half=a.c2f_half, c2f_passes=a.c2f_passes), bounds)
    instructions = pickle.load(open("instructions/peract/instructions.pkl", "rb"))
    env = Environment(action_mode=MoveArmThenGripper(EndEffectorPoseViaPlanning(collision_checking=False),
                                                     Discrete()),
                      obs_config=make_obs_config([256, 256], True), headless=True)
    env.launch()
    cur = {"task": a.task, "var": 0}
    install_region_hook(env, lambda: cur["task"], lambda: cur["var"])
    task = env.get_task(task_file_to_task_class(a.task))
    tip = env._robot.arm.get_tip()
    done = set()
    if Path(a.out).exists():
        done = {json.loads(l)["episode"] for l in open(a.out)}
    e0, e1 = map(int, a.episodes.split(":"))
    for ep in range(e0, e1):
        if ep in done:
            continue
        info = pickle.load(open(f"data/partzoom/seeds/test/{a.task}/ep{ep}.pkl", "rb"))
        var = info["variation"]; cur["var"] = var
        task.set_variation(var)
        torch.manual_seed(ep); random.seed(ep)          # eval_rollouts convention (seed 0)
        _, obs = task.reset_to_demo(Demo([], random_seed=info["random_seed"]))
        instr = random.choice(list(instructions[a.task][var]))[None].cuda()
        move = Mover(task, max_tries=a.max_tries)
        if a.task == 'insert_onto_square_peg':
            name, target = 'square_ring', _chosen_pillar()
        else:
            name = SHAPE_NAMES[var]; target = Object.get_object(f'{name}_drop_point')
        obj = Object.get_object(name); ref = ref_all[name]; n = FOLD[name]
        rec = {"episode": ep, "variation": var, "object": name, "mode": a.mode, "pre_delta": a.pre_delta,
               "corrections": [], "cmd_vs_tip_yaw": [],
               "fail_type": "timeout", "success": False}
        grippers, prev_open, reward = [], 1, 0.0
        for step in range(a.max_steps):
            rgb, pcd, grip = obs_inputs(obs)
            grippers.append(grip)
            hist = torch.stack(grippers[-3:])[None]
            hist = F.pad(hist, (0, 0, 3 - hist.shape[1], 0), mode='replicate')
            with torch.no_grad():
                kw = {}
                if a.region_source != "none":
                    key = "object_regions" if a.region_source == "object" else "part_regions"
                    kw["regions"] = torch.from_numpy(obs.misc[key])[None].cuda()
                traj = model(torch.zeros(1, 1, 8).cuda(), torch.zeros(1, 1, dtype=torch.bool).cuda(),
                             rgb.cuda(), pcd.cuda(), instr, hist[..., :7].cuda(), run_inference=True, **kw)
            action = traj[-1].cpu().numpy(); action[:, -1] = action[:, -1].round()
            new_open = int(action[-1, -1])
            grasp, release = prev_open == 1 and new_open == 0, prev_open == 0 and new_open == 1
            if a.pre_delta and step == 0 and new_open == 1:
                Tc, To = to_T(action[-1, :7]), obj.get_matrix()
                e1 = yaw_dev((np.linalg.inv(Tc) @ To)[:3, :3], np.array(ref["R0"]), n)
                d = e1 if a.pre_delta == "align" else float(a.pre_delta)
                Rl = np.eye(4); Rl[:3, :3] = rz(d)
                for i in range(len(action)):
                    action[i, :7] = from_T(to_T(action[i, :7]) @ Rl, action[i, 3:7])
                rec["pre"] = {"delta": d, "intended_yaw": e1, "intended_yaw_after": yaw_dev(
                    (np.linalg.inv(to_T(action[-1, :7])) @ To)[:3, :3], np.array(ref["R0"]), n)}
            if step < 3:
                rec["cmd_vs_tip_yaw"].append(local_yaw(to_T(action[-1, :7])[:3, :3], tip.get_matrix()[:3, :3]))
            H = np.linalg.inv(tip.get_matrix()) @ obj.get_matrix()
            held = prev_open == 0 and np.linalg.norm(H[:3, 3]) < 0.03
            if held and (a.mode == "carry" or (a.mode == "release" and release)):
                H0, dy = corrected_inhand(H, ref, n)
                C = H0 @ np.linalg.inv(H)
                for i in range(len(action)):
                    action[i, :7] = from_T(to_T(action[i, :7]) @ C, action[i, 3:7])
                rec["corrections"].append({"step": step + 1, "release": bool(release), "yaw_deg": -dy,
                                           "shift_mm": float(np.linalg.norm(C[:3, 3]) * 1000)})
            snaps = []
            watch = (grasp and "grasp" not in rec) or (release and "release" not in rec)
            if watch:
                orig_step = task.step

                def rec_step(x, _orig=orig_step):
                    o = _orig(x)
                    snaps.append((tip.get_matrix(), obj.get_matrix()))
                    return o
                task.step = rec_step
            try:
                for act in action:
                    obs, reward, _, _ = move(act)
            except (IKError, ConfigurationPathError, InvalidActionError) as e:
                rec["fail_type"] = "planning:" + type(e).__name__
            finally:
                if watch:
                    task.step = orig_step
            if watch and len(snaps) >= 2:
                (Tg0, To0), (Tg1, To1) = snaps[-2], snaps[-1]     # arm at pose (gripper unchanged), then gripper change
                H_before, H_after = np.linalg.inv(Tg0) @ To0, np.linalg.inv(Tg1) @ To1
                s = {"step": step + 1, "before": inhand_stats(H_before, ref, n), "after": inhand_stats(H_after, ref, n),
                     "cmd_xyz_mm": (action[-1, :3] * 1000).tolist(), "tip_xyz_mm": (Tg0[:3, 3] * 1000).tolist(),
                     "stall_mm": float((Tg0[2, 3] - action[-1, 2]) * 1000),
                     "obj_xyz_mm": (To0[:3, 3] * 1000).tolist(), "target_xyz_mm": (target.get_position() * 1000).tolist()}
                rec["grasp" if grasp else "release"] = s
            prev_open = new_open
            rec["steps"] = step + 1
            if reward == 1:
                rec["success"], rec["fail_type"] = True, "success"
                break
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        g, r = rec.get("grasp", {}), rec.get("release", {})
        print(f"ep{ep} var{var} {name} success={rec['success']} steps={rec.get('steps')} "
              f"grasp aim yaw={g.get('before', {}).get('yaw_dev_deg', float('nan')):.1f} "
              f"after close={g.get('after', {}).get('yaw_dev_deg', float('nan')):.1f} "
              f"release yaw={r.get('before', {}).get('yaw_dev_deg', float('nan')):.1f} "
              f"stall={r.get('stall_mm', float('nan')):.1f} pre={rec.get('pre', {}).get('delta', float('nan')):.1f} corr={[round(c['yaw_deg'], 1) for c in rec['corrections']]}",
              flush=True)
    env.shutdown()


if __name__ == "__main__":
    main()
