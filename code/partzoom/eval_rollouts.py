"""Closed-loop RLBench evaluation for 3D Diffuser Actor variants.

Mirrors online_evaluation_rlbench/evaluate_policy.py (keypose prediction,
EndEffectorPoseViaPlanning without collision checking, max 25 steps,
max_tries 2, 100 diffusion steps), but episodes are restored from our own
seed files and oracle regions are read from the live simulator each step.
"""
import argparse
import fcntl
import glob
import json
import os
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pyrep.const import RenderMode
from pyrep.errors import IKError, ConfigurationPathError
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.backend.exceptions import InvalidActionError
from rlbench.demo import Demo
from rlbench.environment import Environment

from utils.utils_with_rlbench import Mover, transform, task_file_to_task_class
from utils.common_utils import get_gripper_loc_bounds
from partzoom.generate_demos import make_obs_config, CAMERAS
from partzoom.model import PartZoomDiffuserActor, load_released_weights
from partzoom.regions import install_region_hook
from partzoom.main_partzoom import random_regions
from partzoom.grasp_metrics import GraspTracker, scene_poses, target_and_ref, wrap


def build_model(a, bounds):
    m = PartZoomDiffuserActor(
        backbone='clip', image_size=(256, 256), embedding_dim=120,
        num_vis_ins_attn_layers=2, use_instruction=True,
        fps_subsampling_factor=5, gripper_loc_bounds=bounds,
        rotation_parametrization='6D', quaternion_format='wxyz',
        diffusion_timesteps=100, nhist=3, relative=False, lang_enhanced=False,
        token_mode=a.token_mode, zoom=bool(a.zoom), zoom_tokens=a.zoom_tokens,
        rel_cap=a.rel_cap, crop_size=a.crop_size, crop_margin=a.crop_margin,
        zoom_phase=bool(getattr(a, "zoom_phase", 0)),
        zoom_xattn=bool(getattr(a, "zoom_xattn", 0)))
    missing, unexpected = load_released_weights(m, a.checkpoint)
    print("missing", missing, "unexpected", unexpected)
    return m.cuda().eval()


def obs_inputs(obs):
    rgb = [getattr(obs, f"{c}_rgb") for c in CAMERAS]
    pc = [getattr(obs, f"{c}_point_cloud") for c in CAMERAS]
    state = transform({"rgb": rgb, "pc": pc}).reshape(2, len(CAMERAS), 3, 256, 256)
    rgb = (state[0] / 2 + 0.5)[None]  # (1, ncam, 3, H, W) in [0,1]
    pcd = state[1][None]
    grip = torch.from_numpy(
        np.concatenate([obs.gripper_pose, [obs.gripper_open]])).float()
    return rgb, pcd, grip


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--seed_dir", default="data/partzoom/seeds/test")
    p.add_argument("--episodes", type=str, default="0:50",
                   help="start:end episode ids")
    p.add_argument("--output", required=True)
    p.add_argument("--token_mode", default="fps")
    p.add_argument("--zoom", type=int, default=0)
    p.add_argument("--zoom_tokens", type=int, default=256)
    p.add_argument("--rel_cap", type=float, default=0.5)
    p.add_argument("--crop_size", type=int, default=128)
    p.add_argument("--crop_margin", type=float, default=0.25)
    p.add_argument("--zoom_phase", type=int, default=0)
    p.add_argument("--zoom_xattn", type=int, default=0)
    p.add_argument("--region_source", default="part")  # part|object|random|none
    p.add_argument("--region_noise", type=float, default=0.0,
                   help="std (m) of Gaussian shift applied to region boxes")
    p.add_argument("--max_steps", type=int, default=25)
    p.add_argument("--max_tries", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--grasp_metrics", type=int, default=0,
                   help="log grasp-yaw events (partzoom/grasp_metrics.py) and the "
                        "initial pose of every task shape")
    p.add_argument("--oracle_grasp_yaw", type=int, default=0,
                   help="diagnostic (needs --grasp_metrics 1): replace the predicted yaw by the "
                        "object's grasp-frame yaw, modulo symmetry. 1 = at the closing keypose; "
                        "2 = at open keyposes before the target is first held (pre-grasp/approach); "
                        "3 = as 2, but the yaw comes from a linear probe on the policy's CLIP-coarse "
                        "features of the first observation (--probe_params), not from the simulator")
    p.add_argument("--probe_params", default=None,
                   help="probe_yaw.py export output (needed for --oracle_grasp_yaw 3)")
    p.add_argument("--probe_pool", default="box", choices=["box", "all", "radius"],
                   help="mode 3: tokens the probe pools over. box = inside the padded oracle object box "
                        "(as fit by probe_yaw.py); all = every coarse token; radius = tokens within "
                        "--probe_radius of the policy's own predicted approach position (no oracle box)")
    p.add_argument("--probe_radius", type=float, default=0.08, help="m, for --probe_pool radius")
    p.add_argument("--probe_box_noise", type=float, default=0.0,
                   help="mode 3, box pooling: std (m) of a Gaussian shift of the object box, per axis, "
                        "drawn once per episode (seeded by the episode index)")
    # Read & Compensate (rc_probe.py, results/read_compensate/)
    p.add_argument("--approach_nearest", default="pred", choices=["pred", "current"],
                   help="modes 2/3: of the symmetric equivalents of the corrected approach yaw, keep the one nearest "
                        "the predicted yaw (rounds 6a-6b) or nearest the gripper's current yaw")
    p.add_argument("--release_comp", type=int, default=0,
                   help="needs --grasp_metrics 1. Once the gripper holds something and is > 5 cm above where it "
                        "closed, turn the release keypose by -e (e = in-hand yaw vs the nominal grip, mod the "
                        "object's own symmetry) about the tip's vertical axis, then by the symmetry step about the "
                        "object centre nearest the gripper's current yaw. 1 = e from the in-hand probe "
                        "(--inhand_params, tokens within its radius of the tip); 2 = e from the simulator (oracle)")
    p.add_argument("--inhand_params", default=None, help="rc_probe.py inhand-fit export")
    p.add_argument("--approach_objects", nargs="*", default=None,
                   help="shape-aware: correct the approach yaw (modes 2/3) only when grasping these objects (default all)")
    p.add_argument("--comp_objects", nargs="*", default=None,
                   help="shape-aware: compensate the release (--release_comp) only for these objects (default all); "
                        "others are logged as with --release_log")
    p.add_argument("--search_objects", nargs="*", default=None,
                   help="variant (e): contact search before opening at the release, for these objects "
                        "(rc_comp.contact_search); needs --release_comp or --release_log")
    p.add_argument("--release_log", type=int, default=0,
                   help="log in-hand yaw and the release-time object yaw error without compensating (controls)")
    p.add_argument("--frames_dir", default=None,
                   help="presentation renders: save a front-camera PNG every --frame_every physics steps to "
                        "<frames_dir>/<task>_ep<ep>/ (plus keyframes.json: frame index at each policy step)")
    p.add_argument("--frame_every", type=int, default=2)
    p.add_argument("--frame_lookat", type=float, nargs=6, default=None,
                   help="recording camera eye xyz then target xyz (world, m); default: the cam_front pose")
    p.add_argument("--frame_fov", type=float, default=55)
    p.add_argument("--frame_res", type=int, nargs=2, default=[640, 480])
    p.add_argument("--instructions",
                   default="instructions/peract/instructions.pkl")
    a = p.parse_args()
    # one writer per output file: a second process on the same --output exits here (round-6b race fix;
    # the lock is released by the OS when this process ends, however it ends)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    lock_f = open(str(a.output) + ".lock", "w")
    try:
        fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"OUTPUT_LOCKED: {a.output} is being written by another process")
    assert not (a.oracle_grasp_yaw and not a.grasp_metrics), "--oracle_grasp_yaw needs --grasp_metrics 1"
    assert a.oracle_grasp_yaw != 3 or a.probe_params, "--oracle_grasp_yaw 3 needs --probe_params"
    probe_params = dict(np.load(a.probe_params)) if a.oracle_grasp_yaw == 3 else None
    assert not (a.release_comp and not a.grasp_metrics), "--release_comp needs --grasp_metrics 1"
    assert a.release_comp != 1 or a.inhand_params, "--release_comp 1 needs --inhand_params"
    inhand_params = dict(np.load(a.inhand_params)) if a.release_comp == 1 else None
    if a.release_comp or a.release_log:
        from partzoom import rc_comp
    if probe_params is not None and "pool" in probe_params:  # probe_variants.py exports record their pooling
        assert str(probe_params["pool"]) == a.probe_pool, (str(probe_params["pool"]), a.probe_pool)
        if a.probe_pool == "radius":
            assert abs(float(probe_params["radius"]) - a.probe_radius) < 1e-6, "probe fit with another radius"

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    bounds = get_gripper_loc_bounds(
        "tasks/18_peract_tasks_location_bounds.json", buffer=0.04, task=None)
    model = build_model(a, bounds)
    with open(a.instructions, "rb") as f:
        instructions = pickle.load(f)

    env = Environment(
        action_mode=MoveArmThenGripper(
            arm_action_mode=EndEffectorPoseViaPlanning(collision_checking=False),
            gripper_action_mode=Discrete()),
        obs_config=make_obs_config([256, 256], True), headless=True)
    env.launch()
    cur = {"task": None, "var": 0}
    install_region_hook(env, lambda: cur["task"], lambda: cur["var"])
    rec_cam = None
    if a.frames_dir:
        from PIL import Image
        from pyrep.objects.vision_sensor import VisionSensor
        src = VisionSensor("cam_front")
        rec_cam = VisionSensor.create(list(a.frame_res), view_angle=a.frame_fov, near_clipping_plane=0.01,
                                      far_clipping_plane=10.0)
        if a.frame_lookat:
            from scipy.spatial.transform import Rotation
            eye, tgt = np.array(a.frame_lookat[:3]), np.array(a.frame_lookat[3:])
            z = (tgt - eye) / np.linalg.norm(tgt - eye)            # sensor looks along +z
            x = np.cross([0, 0, 1.0], z); x /= np.linalg.norm(x)
            y = np.cross(z, x)
            rec_cam.set_pose(np.concatenate([eye, Rotation.from_matrix(np.stack([x, y, z], 1)).as_quat()]))
        else:
            rec_cam.set_pose(src.get_pose())
        rec_cam.set_explicit_handling(1)
        frec = {"dir": None, "n": 0, "k": 0}
        _step = env._pyrep.step

        def grab():
            rec_cam.handle_explicitly()
            img = (np.clip(rec_cam.capture_rgb(), 0, 1) * 255).astype(np.uint8)
            Image.fromarray(img).save(frec["dir"] / f"f{frec['n']:05d}.png"); frec["n"] += 1

        def step_and_grab():
            _step()
            if frec["dir"] is not None:
                frec["k"] += 1
                if frec["k"] % a.frame_every == 0:
                    grab()
        env._pyrep.step = step_and_grab

    out_path = Path(a.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out_path.exists():
        for line in open(out_path):
            r = json.loads(line)
            done[(r["task"], r["episode"])] = r
    e0, e1 = [int(x) for x in a.episodes.split(":")]
    rng = np.random.RandomState(a.seed)

    for task_str in a.tasks:
        task = env.get_task(task_file_to_task_class(task_str))
        cur["task"] = task_str
        for ep in range(e0, e1):
            sf = Path(a.seed_dir) / task_str / f"ep{ep}.pkl"
            if not sf.exists() or (task_str, ep) in done:
                continue
            info = pickle.load(open(sf, "rb"))
            var = info["variation"]
            cur["var"] = var
            task.set_variation(var)
            demo = Demo([], random_seed=info["random_seed"])
            # deterministic per-episode policy noise and instruction choice
            torch.manual_seed(a.seed * 100003 + ep)
            random.seed(a.seed * 100003 + ep)
            _, obs = task.reset_to_demo(demo)
            tracker, init_poses = None, None
            if a.grasp_metrics:
                init_poses = scene_poses(task)
                if target_and_ref(task_str, var) is not None:
                    tracker = GraspTracker(env, task_str, var)
            instr = random.choice(list(instructions[task_str][var]))[None].cuda()
            if rec_cam is not None:
                frec.update(dir=Path(a.frames_dir) / f"{task_str}_ep{ep}", n=0, k=0, keys=[])
                frec["dir"].mkdir(parents=True, exist_ok=True)
                grab()
            move = Mover(task, max_tries=a.max_tries)
            grippers = []
            reward, success, fail_type = 0.0, False, "timeout"
            steps, infer_times, stats_log, pred_log, oracle_log = 0, [], [], [], []
            probe_info = None
            comp_mode = a.release_comp if (tracker is None or a.comp_objects is None
                                           or tracker.obj_name in a.comp_objects) else 0
            comp = rc_comp.Compensator(env, tracker, task_str, comp_mode, inhand_params) \
                if (a.release_comp or a.release_log) and tracker is not None else None
            if probe_params is not None and tracker is not None and tracker.period is not None:
                # probe-guided approach: object yaw from the first observation, once per episode
                from partzoom.probe_yaw import PAD, coarse_tokens, pool, probe_predict
                rgb0, pcd0, _ = obs_inputs(obs)
                i0 = list(instructions[task_str][var])[0][None].cuda()  # as in probe_yaw.py extract
                toks, tpos = coarse_tokens(model, rgb0.cuda(), pcd0.cuda(), i0)
                tru = tracker.true_yaw_down()
                probe_info = {"pool": a.probe_pool, "theta_true": tru}

                def probe_from(feat):
                    key = f"{task_str}:{tracker.obj_name}"
                    key = key if f"{key}/mean" in probe_params else task_str   # per-shape head if exported
                    th = probe_predict(probe_params, key, feat.float().cpu().numpy(), tracker.period)
                    probe_info["head"] = key
                    probe_info.update({"theta_probe": th, "probe_err": wrap(th - tru, tracker.period)})

                if a.probe_pool == "box":
                    b = torch.as_tensor(np.asarray(obs.misc["object_regions"])[0]).float().cuda()
                    b = torch.stack([b[0] - PAD, b[1] + PAD])
                    if a.probe_box_noise > 0:
                        sh = np.random.RandomState(a.seed * 100003 + ep + 17).normal(0, a.probe_box_noise, 3)
                        b = b + torch.as_tensor(sh).float().cuda()
                        probe_info["box_shift_m"] = sh.tolist()
                    mu, _, n, _ = pool(toks, tpos, b, b.mean(0))
                    probe_info["n_tokens"] = n
                    probe_from(mu)
                elif a.probe_pool == "all":
                    probe_info["n_tokens"] = len(toks)
                    probe_from(toks.mean(0))
                # radius: pooled at the first approach keypose, around its predicted position (below)
            for step_id in range(a.max_steps):
                rgb, pcd, grip = obs_inputs(obs)
                grippers.append(grip)
                hist = torch.stack(grippers[-3:])[None]
                hist = F.pad(hist, (0, 0, 3 - hist.shape[1], 0), mode='replicate')
                regions = None
                if a.region_source != "none":
                    key = "object_regions" if a.region_source == "object" \
                        else "part_regions"
                    regions = torch.from_numpy(obs.misc[key])[None]
                    if a.region_source == "random":
                        regions = random_regions(regions, bounds)
                    if a.region_noise > 0:
                        shift = torch.from_numpy(rng.normal(
                            0, a.region_noise, (1, regions.shape[1], 1, 3))
                        ).float()
                        regions = regions + shift
                    regions = regions.cuda()
                kw = {}
                if a.zoom_phase:
                    kw["gripper_open"] = torch.tensor([float(obs.gripper_open) > 0.5]).cuda()
                torch.cuda.synchronize()
                t0 = time.time()
                with torch.no_grad():
                    traj = model(
                        torch.zeros(1, 1, 8).cuda(),
                        torch.zeros(1, 1, dtype=torch.bool).cuda(),
                        rgb.cuda(), pcd.cuda(), instr,
                        hist[..., :7].cuda(), run_inference=True,
                        regions=regions, **kw)
                torch.cuda.synchronize()
                infer_times.append(time.time() - t0)
                stats_log.append(dict(model.last_stats))
                action = traj[-1].cpu().numpy()
                action[:, -1] = action[:, -1].round()
                pred_log.append(action[-1].tolist())
                if comp is not None:
                    comp.observe(step_id, obs, model, rgb, pcd, instr)
                steps = step_id + 1
                if rec_cam is not None:
                    frec["keys"].append(frec["n"])
                try:
                    for act in action:
                        prev_open = float(obs.gripper_open)
                        if a.oracle_grasp_yaw and tracker is not None and prev_open > 0.5:
                            # 1: closing keypose; 2: open keyposes before the target is first held
                            hit = (act[7] < 0.5) if a.oracle_grasp_yaw == 1 else \
                                (act[7] > 0.5 and not tracker.target_held_before())
                            if hit and a.approach_objects is not None and tracker.obj_name not in a.approach_objects:
                                hit = False   # shape-aware: no approach correction for this object
                            if hit:
                                if a.oracle_grasp_yaw == 3 and probe_info is not None \
                                        and "theta_probe" not in probe_info:  # radius pooling
                                    from partzoom.probe_yaw import radius_pool
                                    c = torch.as_tensor(np.asarray(act[:3], np.float64)).float().cuda()
                                    mu, n = radius_pool(toks, tpos, c, a.probe_radius)
                                    probe_info.update({"n_tokens": n, "centre": [float(v) for v in act[:3]]})
                                    probe_from(mu)
                                cur_q = obs.gripper_pose[3:7] if a.approach_nearest == "current" else None
                                e = tracker.oracle_fix(act, cur_q) if a.oracle_grasp_yaw != 3 else \
                                    tracker.probe_fix(act, probe_info and probe_info.get("theta_probe"), cur_q)
                                if e is not None:
                                    oracle_log.append({"step": step_id, "removed_deg": e,
                                                       "executed": [float(v) for v in act]})
                        if comp is not None:
                            comp.before_act(step_id, act, obs, prev_open)
                            if (a.search_objects and tracker.obj_name in a.search_objects and comp.active
                                    and prev_open < 0.5 and act[7] > 0.5 and not comp.searches):
                                comp.searches.append(dict(step=step_id, **rc_comp.contact_search(
                                    env, task, tracker.obj_name, act, sim_obj=tracker.obj)))
                        if tracker is not None:
                            tracker.before_step()
                        obs, reward, terminate, _ = move(act)
                        if tracker is not None:
                            tracker.after_step(step_id, prev_open, obs)
                    if reward == 1:
                        success, fail_type = True, "success"
                        break
                except (IKError, ConfigurationPathError, InvalidActionError) as e:
                    fail_type = "planning:" + type(e).__name__
                    # upstream continues after planner errors
            rec = {
                "task": task_str, "episode": ep, "variation": var,
                "success": success, "reward": float(reward), "steps": steps,
                "fail_type": fail_type,
                "n_demo_keyframes": info["n_keyframes"],
                "infer_time_mean": float(np.mean(infer_times)),
                "stats_mean": {k: float(np.mean([s.get(k, 0) for s in stats_log]))
                               for k in (stats_log[0].keys() if stats_log else [])},
                "pred_keyposes": pred_log,
            }
            yaw_msg = ""
            if a.grasp_metrics:
                rec["init_poses"] = init_poses
                rec["grasp"] = tracker.summary() if tracker is not None else None
                if comp is not None:
                    rec["release_comp"] = comp.summary()
                if a.oracle_grasp_yaw:
                    rec["oracle"] = {"mode": {1: "grasp", 2: "pregrasp", 3: "probe_pregrasp"}[a.oracle_grasp_yaw],
                                     "events": oracle_log, "probe": probe_info}
                g = rec["grasp"] and rec["grasp"]["first_target_grasp"]
                if g and "yaw_err_deg" in g:
                    yaw_msg = f" yaw_err={g['yaw_err_deg']:+.1f}"
            if rec_cam is not None:
                grab()
                (frec["dir"] / "keyframes.json").write_text(json.dumps(
                    {"keyframe_frames": frec["keys"], "n_frames": frec["n"], "success": success,
                     "fail_type": fail_type}))
                frec["dir"] = None
            with open(out_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            done[(task_str, ep)] = rec
            ntask = [r for r in done.values() if r["task"] == task_str]
            sr = np.mean([r["success"] for r in ntask])
            print(f"{task_str} ep{ep} var{var} success={success} steps={steps} "
                  f"fail={fail_type} infer={np.mean(infer_times):.2f}s "
                  f"running SR {sr:.3f} ({len(ntask)}){yaw_msg}", flush=True)
    env.shutdown()


if __name__ == "__main__":
    main()
