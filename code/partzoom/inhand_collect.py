"""Read & Compensate, step 1: in-hand yaw probe data (no policy, CPU only).

For each train (or val) scene of insert peg / sort shape: reset from the stored seed, take the demo's
approach / grasp / lift keyposes, align them to the reset scene's object (planar correction; identity unless
the reset differs from the demo), turn them by a random yaw offset delta ~ U(-25, 25) deg about the vertical
through the grasp point, execute approach -> close -> lift, then the demo's transport keypose. Records the
policy-view observation (4 cameras, 256 px, rgb + point cloud, gripper pose) at
  "transport"   = after the lift (the observation the policy predicts the transport keypose from)
  "pre_release" = after the transport keypose (the policy predicts the release from it)
labelled with the TRUE in-hand yaw measured in the simulator: object yaw relative to the gripper, minus the
demo's nominal grip, wrapped modulo the object's own visual symmetry (ring/cube 90, prism 120, star 72,
moon 360). Cylinder (yaw-free) is skipped. One file per scene (resumable).

Prism second pass (flipped grasps, ~60 deg off): --objects triangular_prism --offset 60 --tag _wide
(other seeds, so fresh offsets).

usage (from code/, under xvfb-run, CUDA_VISIBLE_DEVICES=):
  python partzoom/inhand_collect.py --split train --episodes 0:100 --out eval_logs/partzoom/read_comp/inhand
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import blosc
import numpy as np
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.backend.utils import task_file_to_task_class
from rlbench.demo import Demo
from rlbench.environment import Environment

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from partzoom.diag2_expert import M  # noqa
from partzoom.canon_relabel import SHAPES, T_GO, DROP, wrap, yaw, obj_origin_xy, rot_about, to_vec, phases  # noqa
from partzoom.generate_demos import make_obs_config, CAMERAS  # noqa

VIS = {"square_ring": 90.0, "cube": 90.0, "triangular_prism": 120.0, "star": 72.0, "moon": 360.0}
TASKS = ["insert_onto_square_peg", "place_shape_in_shape_sorter"]


def planar(xy_from, xy_to, dpsi):
    """T = Trans(xy_to) Rz(dpsi) Trans(-xy_from)"""
    a = np.radians(dpsi); c, s = np.cos(a), np.sin(a)
    T = np.eye(4); T[:2, :2] = [[c, -s], [s, c]]
    T[:2, 3] = np.asarray(xy_to) - T[:2, :2] @ np.asarray(xy_from)
    return T


def inhand(tip, To, obj):
    """object yaw relative to the gripper, minus the nominal grip, mod the object's visual period"""
    return wrap(wrap(yaw(To) - yaw(tip)) + T_GO[obj][1], VIS[obj])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["train", "val"], required=True)
    p.add_argument("--tasks", nargs="+", default=TASKS)
    p.add_argument("--episodes", default="0:100")
    p.add_argument("--offset", type=float, default=25.0, help="delta ~ U(-offset, offset) deg")
    p.add_argument("--seed", type=int, default=0, help="offset seed (val uses a different one: fresh offsets)")
    p.add_argument("--objects", nargs="+", default=None, help="only these grasped objects (others not touched)")
    p.add_argument("--tag", default="", help="file-name suffix, e.g. _wide for a second pass with other offsets")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    e0, e1 = [int(x) for x in a.episodes.split(":")]
    env = Environment(MoveArmThenGripper(EndEffectorPoseViaPlanning(collision_checking=False), Discrete()),
                      obs_config=make_obs_config([256, 256], True), headless=True)
    env.launch()
    for t in a.tasks:
        task = env.get_task(task_file_to_task_class(t))
        for ep in range(e0, e1):
            of = Path(a.out, a.split, f"{t}_ep{ep}{a.tag}.blosc")
            if of.exists():
                continue
            sf = Path(f"data/partzoom/seeds/{a.split}/{t}/ep{ep}.pkl")
            if not sf.exists():
                continue
            info = pickle.load(open(sf, "rb")); var = info["variation"]
            obj = "square_ring" if t.startswith("insert") else SHAPES[var]
            if a.objects and obj not in a.objects:
                continue
            rec = {"split": a.split, "task": t, "episode": ep, "variation": var, "object": obj,
                   "offset_range": a.offset, "tag": a.tag}
            of.parent.mkdir(parents=True, exist_ok=True)
            df = Path(f"data/partzoom/packaged/{a.split}/{t}+{var}/ep{ep}.dat")
            if obj == "cylinder" or (t, var, ep) in DROP or not df.exists():
                rec["skip"] = "cylinder" if obj == "cylinder" else "dropped" if df.exists() else "no demo"
                of.write_bytes(blosc.compress(pickle.dumps(rec))); print(rec, flush=True)
                continue
            t0 = time.time()
            A = [np.asarray(x, float).ravel() for x in pickle.loads(blosc.decompress(df.read_bytes()))[2]]
            ph = phases(A)
            ir = None if ph is None else next((i for i in range(ph["grasp"] + 1, len(A)) if A[i][7] > 0.5), None)
            if ir is None or ir < ph.get("lift", ph["grasp"]) + 2:   # needs a transport keypose before the release
                rec.update(skip="no grasp/transport/release in demo", n_kf=len(A), grips=[int(x[7]) for x in A])
                of.write_bytes(blosc.compress(pickle.dumps(rec))); print(rec, flush=True)
                continue
            i_lift = ph.get("lift", ph["grasp"])
            transport = list(range(i_lift + 1, ir))                                 # usually one keypose
            rng = np.random.RandomState(a.seed * 1000003 + TASKS.index(t) * 10007 + ep)
            delta = float(rng.uniform(-a.offset, a.offset))
            task.set_variation(var)
            _, obs = task.reset_to_demo(Demo([], random_seed=info["random_seed"]))
            ob = [o for o in task._task.get_base().get_objects_in_tree() if o.get_name() == obj][0]
            To0 = M(ob.get_pose())
            # align the demo grasp to the reset scene (identity unless the reset differs from the demo)
            Tg = M(A[ph["grasp"]][:7]); xy_l = obj_origin_xy(Tg, obj); psi_l = yaw(Tg) - T_GO[obj][1]
            dpsi = wrap(yaw(To0) - psi_l, VIS[obj])
            Tc = planar(xy_l, To0[:2, 3], dpsi)
            rec.update(delta=delta, align_dxy_mm=float(np.linalg.norm(To0[:2, 3] - xy_l) * 1000), align_dyaw=dpsi,
                       phases=ph, i_release=ir, transport=transport)
            gxy = (Tc @ Tg)[:2, 3]
            steps = []
            for name in ["approach", "grasp", "lift"]:
                if name in ph:
                    T = rot_about(Tc @ M(A[ph[name]][:7]), gxy, delta)
                    steps.append((name, to_vec(T, A[ph[name]][3:7], A[ph[name]][7])))
            steps += [("transport", A[i].astype(np.float32)) for i in transport]
            obs_out, err = [], None
            try:
                for k, (name, act) in enumerate(steps):
                    obs, _, _ = task.step(act)
                    # observation after the lift -> "transport"; after the last transport keypose -> "pre_release"
                    tag = None
                    if name == "lift" or (name == "grasp" and "lift" not in ph):
                        tag = "transport"
                    elif name == "transport" and k == len(steps) - 1:
                        tag = "pre_release"
                    if tag is None:
                        continue
                    tip = M(env._robot.arm.get_tip().get_pose()); To = M(ob.get_pose())
                    held = obj in [o.get_name() for o in env._robot.gripper.get_grasped_objects()]
                    obs_out.append({
                        "phase": tag, "held": held, "inhand_deg": inhand(tip, To, obj),
                        "lifted_mm": float((To[2, 3] - To0[2, 3]) * 1000),
                        "tip": tip.astype(np.float32), "obj_pose": To.astype(np.float32),
                        "gripper_pose": np.asarray(obs.gripper_pose, np.float32),
                        "gripper_open": float(obs.gripper_open),
                        "rgb": np.stack([getattr(obs, f"{c}_rgb") for c in CAMERAS]).astype(np.uint8),
                        "pcd": np.stack([getattr(obs, f"{c}_point_cloud") for c in CAMERAS]).astype(np.float32)})
            except Exception as ex:   # planner failure
                err = f"{type(ex).__name__}: {ex}"[:200]
            rec.update(error=err, obs=obs_out, secs=time.time() - t0)
            of.write_bytes(blosc.compress(pickle.dumps(rec), typesize=4))
            print({k: v for k, v in rec.items() if k != "obs"},
                  [(o["phase"], o["held"], round(o["inhand_deg"], 1), round(o["lifted_mm"])) for o in obs_out], flush=True)
    env.shutdown()


if __name__ == "__main__":
    main()
