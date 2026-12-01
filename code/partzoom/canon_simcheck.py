"""Round 7: check relabelled (canonical) grasps by executing them on the reset training scene.

For a few relabelled train demos per object (reset scene known to match the demo): reset from the stored
seed, execute approach -> grasp (close) -> lift with the canonical labels, then with the original labels on a
fresh reset, and record whether the target is held and how it sits in the hand (yaw modulo the object's
visual symmetry, vs the demo's nominal grip). No policy.
usage (from code/, under xvfb-run): python partzoom/canon_simcheck.py --out ../results/r7_canon/simcheck.json
"""
import argparse, json, pickle, sys
from pathlib import Path
import blosc
import numpy as np
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.backend.utils import task_file_to_task_class
from rlbench.demo import Demo
from rlbench.environment import Environment
from rlbench.observation_config import ObservationConfig
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from partzoom.diag2_expert import M  # noqa
from partzoom.canon_relabel import VIS, T_GO, wrap, yaw  # noqa

p = argparse.ArgumentParser()
p.add_argument("--per_object", type=int, default=3)
p.add_argument("--out", required=True)
a = p.parse_args()
man = json.load(open("data/partzoom/packaged_canon/manifest.json"))
ok = {(r["task"], r["episode"]) for r in json.load(open("../results/diag2/label_symmetry.json"))}
pick, cnt = [], {}
for e in man["episodes"]:
    if e["split"] != "train" or e.get("dropped") or not e["k"] or (e["task"], e["episode"]) not in ok:
        continue
    if cnt.get(e["object"], 0) < a.per_object and set(e["phases"]) == {"approach", "grasp", "lift"}:
        pick.append(e); cnt[e["object"]] = cnt.get(e["object"], 0) + 1

oc = ObservationConfig(); oc.set_all(False)
env = Environment(MoveArmThenGripper(EndEffectorPoseViaPlanning(collision_checking=False), Discrete()),
                  obs_config=oc, headless=True)
env.launch()
out = []
for e in pick:
    task = env.get_task(task_file_to_task_class(e["task"]))
    info = pickle.load(open(f"data/partzoom/seeds/train/{e['task']}/ep{e['episode']}.pkl", "rb"))
    rel = f"train/{e['task']}+{e['variation']}/ep{e['episode']}.dat"
    for label in ["canonical", "original"]:
        root = "data/partzoom/packaged_canon" if label == "canonical" else "data/partzoom/packaged"
        A = [np.asarray(x, float).ravel() for x in pickle.loads(blosc.decompress(open(f"{root}/{rel}", "rb").read()))[2]]
        task.set_variation(info["variation"])
        task.reset_to_demo(Demo([], random_seed=info["random_seed"]))
        obj = [o for o in task._task.get_base().get_objects_in_tree() if o.get_name() == e["object"]][0]
        To0 = M(obj.get_pose())
        err = None
        try:
            for ph in ["approach", "grasp", "lift"]:
                task.step(A[e["phases"][ph]])
        except Exception as ex:   # planner failure
            err = f"{type(ex).__name__}: {ex}"[:200]
        held = e["object"] in [o.get_name() for o in env._robot.gripper.get_grasped_objects()]
        tip = M(env._robot.arm.get_tip().get_pose()); To = M(obj.get_pose())
        Tin = np.linalg.inv(tip) @ To
        off, gyaw = T_GO[e["object"]]
        # nominal in-hand: object yaw relative to tip = -(gyaw) (tip yaw in object frame is gyaw)
        dyaw = wrap(wrap(yaw(To) - yaw(tip)) + gyaw, VIS[e["object"]])
        out.append({"task": e["task"], "episode": e["episode"], "object": e["object"], "k": e["k"],
                    "label": label, "held": held, "error": err, "lifted_mm": float((To[2, 3] - To0[2, 3]) * 1000),
                    "inhand_yaw_vs_nominal_mod_P_deg": dyaw, "tip_xy_from_obj_mm": float(np.linalg.norm(Tin[:2, 3]) * 1000)})
        print(out[-1], flush=True)
env.shutdown()
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
json.dump(out, open(a.out, "w"), indent=1)
