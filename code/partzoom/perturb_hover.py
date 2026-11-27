"""Re-render the insert-peg pre-grasp hover with a wrong gripper yaw ("de-copying" data).

At the pre-grasp keyframe (kf 1) the demo gripper hovers above the peg at exactly the grasp yaw, so
"copy the current yaw" is a perfect shortcut at the grasp step. For each packaged episode this script
resets the simulator to the same demo scene (reset_to_demo with the stored seed). At kf 1 the object
has not been touched yet, so the scene equals the initial state. It then places the arm kinematically
(IK, joints set directly, no physics step, gripper open) at the demo kf-1 position with orientation
R_kf1 · Rz(delta), the same twist convention as GraspTracker.oracle_fix, and renders the 4 cameras
exactly as generate_demos.py does.

Each sample is written as its own small packaged .dat with two index slots:
  slot 0 = kf 0 (gripper pose only; its image is zeros and it is never trained),
  slot 1 = the perturbed hover observation, trained (episode[0] = [1]).
So the gripper history of slot 1 is [kf0, kf0, hover], as in the demos and in closed loop. The target
action is the demo grasp action (ep[2][1]) and the trajectory is [hover, grasp] (dense interpolation to
length 2 keeps the endpoints).

Checks written to <out>/<split>/manifest.jsonl, one row per sample:
  executed tip yaw (twist about the demo kf-1 frame) vs delta, tip position error, scene object
  poses before/after (must be unchanged), and for delta = 0 the difference to the packaged kf-1 frame.

usage (from code/):
  xvfb-run -a -s "-screen 0 1024x768x24" python partzoom/perturb_hover.py --split train \
      --offsets strat:8:25+0 --out data/partzoom_decopy [--start 0 --num 50]
      (the delta = 0 re-render is included so that "re-rendered" is not a cue for "perturbed")
  ... --split val --offsets 0,5,-5,10,-10,15,-15,20,-20,25,-25
  ... --split train --offsets 0 --num 2 --check_only     (fidelity check, writes nothing but the manifest)
"""
import argparse
import glob
import json
import pickle
import sys
import time
from pathlib import Path

import blosc
import einops
import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rlbench.action_modes.action_mode import MoveArmThenGripper  # noqa
from rlbench.action_modes.arm_action_modes import JointVelocity  # noqa
from rlbench.action_modes.gripper_action_modes import Discrete  # noqa
from rlbench.demo import Demo  # noqa
from rlbench.environment import Environment  # noqa

from utils.utils_with_rlbench import task_file_to_task_class  # noqa
from partzoom.generate_demos import CAMERAS, make_obs_config, obs_action, obs_state  # noqa
from partzoom.grasp_metrics import scene_poses, twist_tilt_deg  # noqa
from partzoom.regions import install_region_hook  # noqa


def offsets_for(spec, ep):
    """'strat:K:A' = K stratified uniform draws over [-A, A] (one per bin, seeded by episode);
    otherwise a comma list of degrees."""
    if "+" in spec:  # e.g. strat:8:25+0 = 8 stratified draws plus an unperturbed re-render
        base, extra = spec.split("+", 1)
        return offsets_for(base, ep) + [float(x) for x in extra.split(",")]
    if spec.startswith("strat:"):
        _, k, amp = spec.split(":")
        k, amp = int(k), float(amp)
        rs = np.random.RandomState(10007 + ep)
        edges = np.linspace(-amp, amp, k + 1)
        return [float(rs.uniform(lo, hi)) for lo, hi in zip(edges[:-1], edges[1:])]
    return [float(x) for x in spec.split(",")]


def max_pose_change(a, b):
    dp, dr = 0.0, 0.0
    for k in a:
        pa, pb = np.array(a[k]), np.array(b[k])
        dp = max(dp, float(np.linalg.norm(pa[:3] - pb[:3])))
        qa, qb = pa[3:] / np.linalg.norm(pa[3:]), pb[3:] / np.linalg.norm(pb[3:])
        dr = max(dr, float(np.degrees(2 * np.arccos(np.clip(abs(qa @ qb), 0, 1)))))
    return dp, dr


def place(arm, pos, quat, seed_joints):
    """IK for the tip pose; Jacobian from seed_joints, else sampling (closest config to the seed)."""
    if seed_joints is not None:
        arm.set_joint_positions(seed_joints, disable_dynamics=True)
        try:
            q = arm.solve_ik_via_jacobian(pos, quaternion=quat)
            return q, "jacobian"
        except Exception:  # noqa
            pass
    qs = arm.solve_ik_via_sampling(pos, quaternion=quat, ignore_collisions=True, trials=600, max_configs=8)
    if seed_joints is not None:
        qs = sorted(qs, key=lambda q: np.abs(np.array(q) - np.array(seed_joints)).sum())
    return qs[0], "sampling"


def render_state(task, arm, q):
    arm.set_joint_positions(q, disable_dynamics=True)
    obs = task.get_observation()
    st = einops.rearrange(obs_state(obs), "(m n ch) h w -> n m ch h w", ch=3, n=len(CAMERAS), m=2).numpy()
    return obs, st


def mismatch(st_new, st_ref):
    """Share of pixels (all cameras) whose world point moved by > 1 cm: arm-configuration mismatch."""
    return float((np.linalg.norm(st_new[:, 1] - st_ref[:, 1], axis=1) > 0.01).mean())


def match_demo_config(task, arm, pos, quat, st_ref, k=64):
    """The demo's joint configuration is not stored. Sample IK configurations for the demo kf-1 tip
    pose and keep the one whose render best matches the packaged kf-1 frame (arm links in the
    shoulder/front views)."""
    qs = arm.solve_ik_via_sampling(pos, quaternion=quat, ignore_collisions=True, trials=1500, max_configs=k)
    best = min(((mismatch(render_state(task, arm, q)[1], st_ref), i) for i, q in enumerate(qs)))
    q = qs[best[1]]
    try:  # refine to the exact tip pose from the matched configuration
        arm.set_joint_positions(q, disable_dynamics=True)
        q = arm.solve_ik_via_jacobian(pos, quaternion=quat)
    except Exception:  # noqa
        pass
    return q, mismatch(render_state(task, arm, q)[1], st_ref), len(qs)


def fidelity(st_new, st_ref, box):
    """st_* (ncam, 2, 3, H, W) as packaged (rgb in [-1, 1], world pcd). Per camera: median |pcd diff| (mm)
    over all pixels, and mean |rgb diff| (0-255 scale) over pixels whose reference point lies in the box."""
    out = {}
    for c, name in enumerate(CAMERAS):
        dp = np.linalg.norm(st_new[c, 1] - st_ref[c, 1], axis=0) * 1000
        pc = st_ref[c, 1].reshape(3, -1).T
        inb = ((pc >= box[0]) & (pc <= box[1])).all(1)
        drgb = (np.abs(st_new[c, 0] - st_ref[c, 0]) * 127.5).reshape(3, -1)
        out[name] = {"pcd_median_mm": float(np.median(dp)), "pcd_p95_mm": float(np.percentile(dp, 95)),
                     "rgb_obj_mae": float(drgb[:, inb].mean()) if inb.any() else None,
                     "rgb_all_mae": float(drgb.mean()), "obj_pixels": int(inb.sum())}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="insert_onto_square_peg")
    p.add_argument("--split", required=True)
    p.add_argument("--packaged", default="data/partzoom/packaged")
    p.add_argument("--seed_dir", default="data/partzoom/seeds")
    p.add_argument("--out", default="data/partzoom_decopy")
    p.add_argument("--offsets", required=True)
    p.add_argument("--start", type=int, default=0, help="index into the sorted episode-file list")
    p.add_argument("--num", type=int, default=10 ** 6)
    p.add_argument("--check_only", action="store_true")
    a = p.parse_args()

    files = sorted(glob.glob(f"{a.packaged}/{a.split}/{a.task}+*/ep*.dat"),
                   key=lambda f: int(Path(f).stem[2:]))[a.start:a.start + a.num]
    out = Path(a.out) / a.split
    out.mkdir(parents=True, exist_ok=True)
    man = open(out / (f"manifest_check_{a.start}.jsonl" if a.check_only else f"manifest_{a.start}.jsonl"), "a")

    env = Environment(action_mode=MoveArmThenGripper(JointVelocity(), Discrete()),
                      obs_config=make_obs_config([256, 256], True), headless=True)
    env.launch()
    task = env.get_task(task_file_to_task_class(a.task))
    cur = {"var": 0}
    install_region_hook(env, lambda: a.task, lambda: cur["var"])
    arm = env._robot.arm
    t0 = time.time()
    for f in files:
        epi, var = int(Path(f).stem[2:]), int(f.split("+")[-1].split("/")[0])
        ep = pickle.loads(blosc.decompress(open(f, "rb").read()))
        g = np.array([x[0].numpy() for x in ep[4]])
        act = np.array([x[0].numpy() for x in ep[2]])
        assert g[1, 7] > 0.5 and act[1, 7] < 0.5 and act[0, 7] > 0.5, f"{f}: kf1 is not the pre-grasp hover"
        info = pickle.load(open(f"{a.seed_dir}/{a.split}/{a.task}/ep{epi}.pkl", "rb"))
        assert info["variation"] == var
        cur["var"] = var
        task.set_variation(var)
        task.reset_to_demo(Demo([], random_seed=info["random_seed"]))
        poses0 = scene_poses(task)
        R1 = Rot.from_quat(g[1, 3:7]).as_matrix()
        box = np.array(ep[7][1])[0]
        # delta = 0 configuration (closest render to the packaged kf 1), the Jacobian seed for delta != 0
        q0, mis0, ncand = match_demo_config(task, arm, g[1, :3], g[1, 3:7], ep[1][1])
        how0 = f"sampling-match({ncand})"
        for d in offsets_for(a.offsets, epi):
            quat = Rot.from_matrix(R1 @ Rot.from_euler("z", d, degrees=True).as_matrix()).as_quat()
            q, how = (q0, how0) if d == 0 else place(arm, g[1, :3], quat, q0)
            obs, st = render_state(task, arm, q)
            hover = obs_action(obs)  # executed tip pose + open
            Rt = Rot.from_quat(hover[3:7].numpy()).as_matrix()
            yaw, tilt = twist_tilt_deg(R1, Rt)
            row = {"episode": epi, "variation": var, "delta": d, "ik": how,
                   "exec_yaw": float(yaw), "exec_tilt": float(tilt),
                   "pos_err_mm": float(np.linalg.norm(hover[:3].numpy() - g[1, :3]) * 1000),
                   "gripper_open": float(hover[7]), "kf1_config_mismatch": mis0,
                   "mismatch_vs_kf1": mismatch(st, ep[1][1])}
            row["obj_dpos_m"], row["obj_drot_deg"] = max_pose_change(poses0, scene_poses(task))
            if abs(d) < 1e-9:
                row["fidelity_vs_packaged_kf1"] = fidelity(st, ep[1][1], box)
            row["regions_match"] = bool(np.allclose(obs.misc["object_regions"], ep[7][1], atol=1e-4)
                                        and np.allclose(obs.misc["part_regions"], ep[6][1], atol=1e-4))
            if not a.check_only:
                states = np.zeros((2,) + st.shape, dtype=np.float32)
                states[1] = st
                h = hover.float()
                item = [[1], states, [ep[2][0], ep[2][1]], [ep[3][0], ep[3][1]],
                        [ep[4][0], h.unsqueeze(0)], [ep[5][0], torch.stack([h, ep[2][1][0]])],
                        [ep[6][0], obs.misc["part_regions"]], [ep[7][0], obs.misc["object_regions"]]]
                dd = out / f"{a.task}+{var}"
                dd.mkdir(parents=True, exist_ok=True)
                name = f"ep{epi}_d{d:+06.1f}.dat"
                with open(dd / name, "wb") as fh:
                    fh.write(blosc.compress(pickle.dumps(item)))
                row["file"] = str(dd / name)
            man.write(json.dumps(row) + "\n")
            man.flush()
            print(f"{a.split} ep{epi} var{var} delta {d:+6.1f} exec_yaw {yaw:+6.2f} tilt {tilt:.2f} "
                  f"pos {row['pos_err_mm']:.2f}mm obj {row['obj_dpos_m']*1000:.3f}mm/{row['obj_drot_deg']:.3f}deg "
                  f"{how} kf1-mismatch {mis0:.4f} elapsed {time.time() - t0:.0f}s", flush=True)
    env.shutdown()


if __name__ == "__main__":
    main()
