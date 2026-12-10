"""The failure mechanism on video: same scene, same policy, same seed; only the pre-grasp yaw differs.

Left panel: baseline_lr1e5 as trained. Right panel: the same policy with its first command (the pre-grasp)
rotated so that its yaw matches the object (oracle, PRIVILEGED; comp_eval.py --pre_delta align). Everything
after that is the policy's own. Each panel: a 640x480 view from the front-camera direction, plus two close-ups
from the same direction (grasp area, target area), and a live readout of the object's yaw in the gripper
(relative to the expert grasp, modulo symmetry) and the arm's stall above its commanded release pose.
Seeding follows comp_eval.py (torch/random seed = episode), so the scenes are the reported test scenes; the
outcome shown is what happened in this re-run (the GPU sampler is not bit-exact).

usage (under xvfb): python partzoom/viz/mechanism_video.py --task insert_onto_square_peg --episodes 1 9
"""
import argparse
import json
import pickle
import random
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
from pyrep.objects.object import Object  # noqa
from pyrep.objects.vision_sensor import VisionSensor  # noqa
from rlbench.action_modes.action_mode import MoveArmThenGripper  # noqa
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning  # noqa
from rlbench.action_modes.gripper_action_modes import Discrete  # noqa
from rlbench.backend.exceptions import InvalidActionError  # noqa
from rlbench.demo import Demo  # noqa
from rlbench.environment import Environment  # noqa
from utils.common_utils import get_gripper_loc_bounds  # noqa
from utils.utils_with_rlbench import Mover, task_file_to_task_class  # noqa
from partzoom.generate_demos import make_obs_config  # noqa
from partzoom.eval_rollouts import build_model, obs_inputs  # noqa
from partzoom.regions import install_region_hook, SHAPE_NAMES, _chosen_pillar  # noqa
from partzoom.inhand import FOLD, yaw_dev, rz  # noqa
from partzoom.comp_eval import to_T, from_T  # noqa
from textutil import text_fit, write_mp4, write_gif  # noqa

VW, VH, INSET = 640, 480, 240
FPS, EVERY, HOLD = 20, 2, 8
TASKN = {"insert_onto_square_peg": "insert peg", "place_shape_in_shape_sorter": "sort shape"}
BG = (14, 17, 28)          # dark navy (RGB frames)
OK, BAD, ACC = (64, 220, 140), (255, 84, 96), (255, 196, 64)


def closeup(front, center, dist, angle):
    """A camera with the front camera's orientation, `dist` m in front of `center`."""
    M = front.get_matrix()
    return VisionSensor.create([INSET, INSET], explicit_handling=True, render_mode=RenderMode.OPENGL,
                               view_angle=angle, position=center - dist * M[:3, 2],
                               orientation=front.get_orientation())


def grab(s):
    s.handle_explicitly()
    return (np.clip(s.capture_rgb(), 0, 1) * 255).astype(np.uint8)


def run(env, task, a, info, ep, model, sensors, instructions, ref_all, align):
    var = info["variation"]
    task.set_variation(var)
    torch.manual_seed(ep); random.seed(ep)
    _, obs = task.reset_to_demo(Demo([], random_seed=info["random_seed"]))
    instr = random.choice(list(instructions[a.task][var]))[None].cuda()
    move = Mover(task, max_tries=2)
    if a.task == "insert_onto_square_peg":
        name, target = "square_ring", _chosen_pillar()
    else:
        name = SHAPE_NAMES[var]; target = Object.get_object(f"{name}_drop_point")
    obj = Object.get_object(name); ref = ref_all[name]; n = FOLD[name]
    tip = env._robot.arm.get_tip()
    main, c1, c2 = sensors["main"], closeup(sensors["front"], obj.get_position(), 0.45, 20.0), \
        closeup(sensors["front"], target.get_position() + np.array([0, 0, 0.03]), 0.45, 20.0)
    st = {"cap": "", "yaw": None, "stall": None, "n": 0, "held": False, "minz": None}
    frames = []

    def compose():
        p = np.zeros((VH, VW + INSET, 3), np.uint8); p[:] = BG
        p[:, :VW] = grab(main)
        p[:INSET, VW:] = grab(c1); p[INSET:2 * INSET, VW:] = grab(c2)
        p = text_fit(p, "close-up: grasp", VW, VW + INSET, 2, 15, col=(255, 255, 255), box=(0, 0, 0), pad=3)
        p = text_fit(p, "close-up: target", VW, VW + INSET, INSET + 2, 15, col=(255, 255, 255), box=(0, 0, 0), pad=3)
        if st["cap"]:
            p = text_fit(p, st["cap"], 0, VW, 8, 21, col=(255, 255, 255), box=(0, 0, 0), pad=6)
        y = VH - 64
        if st["yaw"] is not None:
            col = OK if abs(st["yaw"]) < 5 else (ACC if abs(st["yaw"]) < 12 else BAD)
            p = text_fit(p, f"object yaw in gripper vs expert grasp: {st['yaw']:+.1f} deg", 0, VW, y, 20,
                         col=col, box=(0, 0, 0), pad=5)
        if st["stall"] is not None:
            col = OK if st["stall"] < 5 else BAD
            p = text_fit(p, f"arm stopped {st['stall']:.0f} mm above its commanded release pose", 0, VW, y + 32, 20,
                         col=col, box=(0, 0, 0), pad=5)
        return p

    def on_step():
        st["n"] += 1
        if st["minz"] is not None:
            st["minz"] = min(st["minz"], float(tip.get_position()[2]))
        if st["held"]:
            H = np.linalg.inv(tip.get_matrix()) @ obj.get_matrix()
            if np.linalg.norm(H[:3, 3]) < 0.03:
                st["yaw"] = yaw_dev(H[:3, :3], np.array(ref["R0"]), n)
        if st["n"] % EVERY == 0:
            frames.append(compose())

    env._scene.register_step_callback(on_step)
    grippers, prev_open, success, outcome = [], 1, False, "timeout (12 steps)"
    try:
        for step in range(12):
            rgb, pcd, grip = obs_inputs(obs)
            grippers.append(grip)
            hist = torch.stack(grippers[-3:])[None]
            hist = F.pad(hist, (0, 0, 3 - hist.shape[1], 0), mode='replicate')
            with torch.no_grad():
                traj = model(torch.zeros(1, 1, 8).cuda(), torch.zeros(1, 1, dtype=torch.bool).cuda(),
                             rgb.cuda(), pcd.cuda(), instr, hist[..., :7].cuda(), run_inference=True)
            action = traj[-1].cpu().numpy(); action[:, -1] = action[:, -1].round()
            new_open = int(action[-1, -1])
            grasp, release = prev_open == 1 and new_open == 0, prev_open == 0 and new_open == 1
            st["cap"] = f"step {step + 1}: " + ("grasp" if grasp else "release" if release else "move")
            if align and step == 0 and new_open == 1:
                Tc, To = to_T(action[-1, :7]), obj.get_matrix()
                d = yaw_dev((np.linalg.inv(Tc) @ To)[:3, :3], np.array(ref["R0"]), n)
                Rl = np.eye(4); Rl[:3, :3] = rz(d)
                for i in range(len(action)):
                    action[i, :7] = from_T(to_T(action[i, :7]) @ Rl, action[i, 3:7])
                st["cap"] = f"step 1: pre-grasp rotated by {d:+.1f} deg to match the object (oracle)"
                for _ in range(FPS):
                    frames.append(compose())
            if grasp:
                st["held"] = True
            if release and st["stall"] is None:
                st["minz"] = 1e9
            for _ in range(HOLD):
                frames.append(compose())
            try:
                for act in action:
                    obs, reward, _, _ = move(act)
            except (IKError, ConfigurationPathError, InvalidActionError) as e:
                st["cap"] = f"step {step + 1}: planner error ({type(e).__name__})"
                reward = 0
            if release and st["stall"] is None:
                st["stall"] = max(0.0, float((st["minz"] - action[-1, 2]) * 1000))
                st["minz"] = None
                st["held"] = False
            prev_open = new_open
            if reward == 1:
                success, outcome = True, f"SUCCESS in {step + 1} steps"
                break
    finally:
        env._scene.register_step_callback(None)
    st["cap"] = outcome
    for _ in range(FPS * 2):
        f = compose()
        cv2.rectangle(f, (0, 0), (VW - 1, VH - 1), OK if success else BAD, 6)
        frames.append(f)
    return frames, success, outcome


def header(width, pw, sep, outcomes, oks, task, ep):
    h = np.zeros((120, width, 3), np.uint8); h[:] = BG
    titles = ["The policy as trained", "Same policy, pre-grasp yaw aligned (oracle)"]
    for i, (t, o, ok) in enumerate(zip(titles, outcomes, oks)):
        x0 = i * (pw + sep)
        h = text_fit(h, t, x0, x0 + pw, 6, 27, bold=True, align="center", col=(255, 255, 255))
        h = text_fit(h, o, x0, x0 + pw, 44, 23, bold=True, align="center", col=OK if ok else BAD)
    h = text_fit(h, f"{TASKN[task]} · held-out test scene {ep} · same scene, seed and weights · "
                 "right panel changes only the first command (privileged)", 0, width, 84, 17,
                 col=(170, 180, 200), align="center")
    return h


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--episodes", type=int, nargs="+", required=True)
    p.add_argument("--out", default=str(Path.home() / "harsh/partzoom_project/figs/visuals/mechanism"))
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    bounds = get_gripper_loc_bounds(str(REPO / "tasks/18_peract_tasks_location_bounds.json"), buffer=0.04, task=None)
    model = build_model(argparse.Namespace(checkpoint=str(REPO / "train_logs/partzoom/baseline_lr1e5/last.pth"),
                                           token_mode="fps", zoom=0, zoom_tokens=256, rel_cap=0.5, crop_size=128,
                                           crop_margin=0.25), bounds)
    instructions = pickle.load(open(REPO / "instructions/peract/instructions.pkl", "rb"))
    ref_all = json.load(open(REPO / f"eval_logs/comp/ref_{a.task}.json"))
    env = Environment(action_mode=MoveArmThenGripper(EndEffectorPoseViaPlanning(collision_checking=False), Discrete()),
                      obs_config=make_obs_config([256, 256], True), headless=True)
    env.launch()
    cur = {"var": 0}
    install_region_hook(env, lambda: a.task, lambda: cur["var"])
    task = env.get_task(task_file_to_task_class(a.task))
    front = env._scene._cam_front
    M = front.get_matrix()
    sensors = {"front": front, "main": VisionSensor.create(
        [VW, VH], explicit_handling=True, render_mode=RenderMode.OPENGL, view_angle=front.get_perspective_angle(),
        position=M[:3, 3] - 0.30 * M[:3, 2], orientation=front.get_orientation())}
    for ep in a.episodes:
        info = pickle.load(open(REPO / f"data/partzoom/seeds/test/{a.task}/ep{ep}.pkl", "rb"))
        cur["var"] = info["variation"]
        res = [run(env, task, a, info, ep, model, sensors, instructions, ref_all, al) for al in (False, True)]
        nf = max(len(r[0]) for r in res)
        cols = [r[0] + [r[0][-1]] * (nf - len(r[0])) for r in res]
        sep = np.zeros((VH, 12, 3), np.uint8); sep[:] = BG
        frames = [np.concatenate([cols[0][i], sep, cols[1][i]], 1) for i in range(nf)]
        hdr = header(frames[0].shape[1], VW + INSET, 12, [r[2] for r in res], [r[1] for r in res], a.task, ep)
        frames = [np.concatenate([hdr, f], 0) for f in frames]
        tag = "_".join("ok" if r[1] else "fail" for r in res)
        stem = out / f"mechanism_{a.task}_ep{ep}_{tag}"
        write_mp4(frames, stem.with_suffix(".mp4"), fps=FPS, crf=23)
        write_gif(frames[::3], stem.with_suffix(".gif"), width=960, ms_per_frame=int(3000 / FPS))
        print(f"{a.task} ep{ep}: {res[0][2]} | aligned: {res[1][2]} -> {stem}.mp4 ({len(frames)} frames)", flush=True)
    env.shutdown()


if __name__ == "__main__":
    main()
