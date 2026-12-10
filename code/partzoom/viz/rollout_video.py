"""Side-by-side closed-loop rollout videos: matched baseline vs. ours on the same test scene.

Each panel = smooth motion from an extra 640x480 camera at the front-camera pose
(rendered for the video only; the policy sees exactly the usual 4 x 256 cameras),
plus two insets showing the tokens the policy used at its latest decision
(front + wrist camera; heat = token density, cyan = oracle part regions,
white ring = predicted next keypose). Seeding matches eval_rollouts.py, so the
episode is the same scene and noise as in the reported evaluation; the outcome
printed in the video is what actually happened in this re-run.

usage (under xvfb):
  python partzoom/viz/rollout_video.py --task insert_onto_square_peg --episode 8
Outputs <out>/rollout_<task>_ep<k>.mp4 (H.264, for slides) and, with --gif, a
smaller .gif for the README.
"""
import argparse
import pickle
import random
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "partzoom/viz"))

from pyrep.const import RenderMode  # noqa
from pyrep.errors import IKError, ConfigurationPathError  # noqa
from pyrep.objects.vision_sensor import VisionSensor  # noqa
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
from partzoom.regions import install_region_hook  # noqa
from token_figs import (coarse_pixels, fine_pixels, heat, overlay,  # noqa
                        draw_regions, TASKS)

T = REPO / "train_logs/partzoom"
MODELS = [  # name, title, ckpt, token_mode, zoom, colour (BGR for cv2 text)
    ("baseline_lr1e5", "Baseline (upstream FPS tokens)", T / "baseline_lr1e5/last.pth", "fps", 0),
    ("both_lr1e5", "Ours (part-aware sampling + part zoom)", T / "both_lr1e5/last.pth", "part", 1),
]
VW, VH, INSET = 640, 480, 240
FPS_OUT, CAPTURE_EVERY, HOLD = 20, 2, 14


def project(xyz, extr, intr):
    R, C = extr[:3, :3], extr[:3, 3:4]
    P = intr @ np.concatenate([R.T, -R.T @ C], 1)
    p = P @ np.append(xyz, 1.0)
    return p[0] / p[2], p[1] / p[2]


from textutil import text_fit, write_mp4 as _mp4, write_gif as _gif  # noqa


def token_inset(model, obs, cam_idx, cam_name, target_xyz):
    """256-px camera image with the tokens the model kept at this decision."""
    d = model.debug
    img = getattr(obs, f"{cam_name}_rgb").astype(np.float32) / 255.0
    pcd = getattr(obs, f"{cam_name}_point_cloud")
    mask = np.zeros(img.shape[:2], bool)
    for lo, hi in obs.misc["part_regions"]:
        mask |= np.all((pcd >= lo - 0.01) & (pcd <= hi + 0.01), -1)
    idx = d["idx_c"][0].cpu().numpy()
    c, x, y = coarse_pixels(idx)
    pts = [(a, b) for cc, a, b in zip(c, x, y) if cc == cam_idx]
    if "idx_f" in d:
        fc, fx, fy = fine_pixels(d["idx_f"][0].cpu().numpy(), d["theta"][0].cpu().numpy())
        pts += [(a, b) for cc, a, b in zip(fc, fx, fy) if cc == cam_idx]
    hm = heat(pts, sigma=9)
    vis = overlay(draw_regions(img, mask) * 0.85, hm, max(hm.max(), 0.02))
    vis = (np.clip(vis, 0, 1) * 255).astype(np.uint8)
    for a, b in pts:
        cv2.circle(vis, (int(a), int(b)), 1, (255, 255, 255), -1)
    u, v = project(target_xyz, obs.misc[f"{cam_name}_camera_extrinsics"],
                   obs.misc[f"{cam_name}_camera_intrinsics"])
    if 0 <= u < 256 and 0 <= v < 256:
        cv2.circle(vis, (int(u), int(v)), 7, (255, 255, 255), 2)
        cv2.circle(vis, (int(u), int(v)), 9, (0, 0, 0), 1)
    vis = cv2.resize(vis, (INSET, INSET), interpolation=cv2.INTER_NEAREST)
    return vis


def run(env, task, task_str, ep_info, ep, model, sensor, instructions, seed=0, max_steps=12):
    """Roll out one model; return a list of composed panel frames + outcome."""
    var = ep_info["variation"]
    task.set_variation(var)
    torch.manual_seed(seed * 100003 + ep)
    random.seed(seed * 100003 + ep)
    _, obs = task.reset_to_demo(Demo([], random_seed=ep_info["random_seed"]))
    instr = random.choice(list(instructions[task_str][var]))[None].cuda()
    move = Mover(task, max_tries=2)
    frames, grippers = [], []
    state = {"insets": None, "caption": "", "n": 0}

    def compose(main):
        panel = np.zeros((VH, VW + INSET, 3), np.uint8)
        panel[:, :VW] = main
        if state["insets"] is not None:
            panel[:INSET, VW:] = state["insets"][0]
            panel[INSET:2 * INSET, VW:] = state["insets"][1]
            panel = text_fit(panel, "front cam: tokens used", VW, VW + INSET, 0, 15,
                             col=(255, 255, 255), box=(0, 0, 0), pad=4)
            panel = text_fit(panel, "wrist cam: tokens used", VW, VW + INSET, INSET, 15,
                             col=(255, 255, 255), box=(0, 0, 0), pad=4)
        else:
            panel = text_fit(panel, "token view appears", VW, VW + INSET, INSET - 30, 15,
                             col=(170, 170, 170), align="center")
            panel = text_fit(panel, "at the first decision", VW, VW + INSET, INSET - 6, 15,
                             col=(170, 170, 170), align="center")
        if state["caption"]:
            panel = text_fit(panel, state["caption"], 0, VW, 8, 22, col=(255, 255, 255),
                             box=(0, 0, 0), pad=6)
        return panel

    def grab():
        sensor.handle_explicitly()
        im = (np.clip(sensor.capture_rgb(), 0, 1) * 255).astype(np.uint8)
        return im

    def on_step():
        state["n"] += 1
        if state["n"] % CAPTURE_EVERY == 0:
            frames.append(compose(grab()))

    env._scene.register_step_callback(on_step)
    success, outcome = False, "timeout (12 steps)"
    try:
        for step in range(max_steps):
            rgb, pcd, grip = obs_inputs(obs)
            grippers.append(grip)
            hist = torch.stack(grippers[-3:])[None]
            hist = F.pad(hist, (0, 0, 3 - hist.shape[1], 0), mode='replicate')
            regions = torch.from_numpy(obs.misc["part_regions"])[None].cuda()
            with torch.no_grad():
                traj = model(torch.zeros(1, 1, 8).cuda(), torch.zeros(1, 1, dtype=torch.bool).cuda(),
                             rgb.cuda(), pcd.cuda(), instr, hist[..., :7].cuda(),
                             run_inference=True, regions=regions)
            action = traj[-1].cpu().numpy()
            action[:, -1] = action[:, -1].round()
            target = action[-1, :3]
            print(f"  [{model.token_mode}{'+zoom' if model.zoom else ''}] step {step + 1} target {np.round(action[-1, :3], 4).tolist()} grip {action[-1, -1]}", flush=True)
            state["insets"] = (token_inset(model, obs, 3, "front", target),
                               token_inset(model, obs, 2, "wrist", target))
            state["caption"] = f"step {step + 1}: predicted keypose -> moving"
            # freeze on the decision so the token view can be read
            still = grab()
            hold_cap = state["caption"]
            state["caption"] = f"step {step + 1}: choosing next keypose"
            for _ in range(HOLD):
                frames.append(compose(still))
            state["caption"] = hold_cap
            try:
                for act in action:
                    obs, reward, terminate, _ = move(act)
                print(f"    reward {reward}", flush=True)
                if reward == 1:
                    success, outcome = True, f"SUCCESS in {step + 1} steps"
                    break
            except (IKError, ConfigurationPathError, InvalidActionError) as e:
                state["caption"] = f"step {step + 1}: planner error ({type(e).__name__})"
    finally:
        env._scene.register_step_callback(None)
    state["caption"] = outcome
    last = grab()
    for _ in range(FPS_OUT * 2):
        f = compose(last)
        col = (60, 200, 60) if success else (220, 40, 40)   # RGB frames
        cv2.rectangle(f, (0, 0), (VW - 1, VH - 1), col, 6)
        frames.append(f)
    return frames, success, outcome


def header(width, titles, outcomes, oks, task, ep, pw, sep):
    """Row 1: method name per panel; row 2: outcome per panel; row 3: shared context line."""
    h = np.full((118, width, 3), 255, np.uint8)
    for i, (t, o, ok) in enumerate(zip(titles, outcomes, oks)):
        x0 = i * (pw + sep)
        h = text_fit(h, t, x0, x0 + pw, 4, 26, bold=True, align="center")
        h = text_fit(h, o, x0, x0 + pw, 42, 22, bold=True, align="center",
                     col=(30, 150, 60) if ok else (200, 40, 40))
    h = text_fit(h, f"{TASKS[task]}  ·  held-out test scene {ep}  ·  same scene, same seed for both"
                 "  ·  part regions are oracle (privileged) inputs", 0, width, 80, 17,
                 col=(100, 100, 100), align="center")
    return h


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--episodes", type=int, nargs="+", required=True)
    p.add_argument("--out", default=str(Path.home() / "harsh/partzoom_project/figs/visuals"))
    p.add_argument("--gif", action="store_true")
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    bounds = get_gripper_loc_bounds(str(REPO / "tasks/18_peract_tasks_location_bounds.json"),
                                    buffer=0.04, task=None)
    models = []
    for name, title, ck, tm, zm in MODELS:
        m = build_model(argparse.Namespace(checkpoint=str(ck), token_mode=tm, zoom=zm, zoom_tokens=256,
                                           rel_cap=0.5, crop_size=128, crop_margin=0.25), bounds)
        m.keep_debug = True
        models.append(m)
    instructions = pickle.load(open(REPO / "instructions/peract/instructions.pkl", "rb"))
    env = Environment(action_mode=MoveArmThenGripper(
        arm_action_mode=EndEffectorPoseViaPlanning(collision_checking=False),
        gripper_action_mode=Discrete()),
        obs_config=make_obs_config([256, 256], True), headless=True)
    env.launch()
    cur = {"task": a.task, "var": 0}
    install_region_hook(env, lambda: cur["task"], lambda: cur["var"])
    task = env.get_task(task_file_to_task_class(a.task))
    front = env._scene._cam_front
    M = front.get_matrix()   # pull back 30 cm along the viewing axis to match the 256-px framing
    sensor = VisionSensor.create([VW, VH], explicit_handling=True, render_mode=RenderMode.OPENGL,
                                 view_angle=front.get_perspective_angle(),
                                 position=M[:3, 3] - 0.30 * M[:3, 2], orientation=front.get_orientation())
    for ep in a.episodes:
        info = pickle.load(open(REPO / f"data/partzoom/seeds/test/{a.task}/ep{ep}.pkl", "rb"))
        cur["var"] = info["variation"]
        res = [run(env, task, a.task, info, ep, m, sensor, instructions) for m in models]
        n = max(len(r[0]) for r in res)
        cols = [r[0] + [r[0][-1]] * (n - len(r[0])) for r in res]
        pw = VW + INSET
        sep = np.full((VH, 12, 3), 255, np.uint8)
        frames = [np.concatenate([cols[0][i], sep, cols[1][i]], 1) for i in range(n)]
        hdr = header(frames[0].shape[1], [t for _, t, *_ in MODELS], [r[2] for r in res],
                     [r[1] for r in res], a.task, ep, pw, sep.shape[1])
        frames = [np.concatenate([hdr, f], 0) for f in frames]
        tag = "_".join("ok" if r[1] else "fail" for r in res)
        stem = out / f"rollout_{a.task}_ep{ep}_{tag}"
        _mp4(frames, stem.with_suffix(".mp4"), fps=FPS_OUT, crf=23)
        if a.gif:
            _gif(frames[::3], stem.with_suffix(".gif"), width=900, ms_per_frame=int(3000 / FPS_OUT))
        print(f"{a.task} ep{ep}: " + " | ".join(f"{m[0]} {r[2]}" for m, r in zip(MODELS, res)),
              f"-> {stem}.mp4 ({len(frames)} frames)", flush=True)
    env.shutdown()


if __name__ == "__main__":
    main()
