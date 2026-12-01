"""diag2: read the expert geometry of every test (and val) scene, no policy and no stepping.

For each seed file: set variation, reset_to_demo, then record every dummy and shape in the task
tree (pose xyz + quat xyzw, parent name). For sort shape the variation's grasp/drop points are
what waypoint1/waypoint4 are set to during the demo (task._set_grasp/_set_drop).
usage (from code/, under xvfb-run): python partzoom/diag2_geometry.py --split test --out ../results/diag2/geometry_test.json
"""
import argparse, json, pickle
from pathlib import Path
import numpy as np
from pyrep.const import ObjectType
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.backend.utils import task_file_to_task_class
from rlbench.demo import Demo
from rlbench.environment import Environment
from rlbench.observation_config import ObservationConfig

p = argparse.ArgumentParser()
p.add_argument("--split", default="test")
p.add_argument("--seed_root", default="data/partzoom/seeds")
p.add_argument("--tasks", nargs="+", default=["insert_onto_square_peg", "place_shape_in_shape_sorter"])
p.add_argument("--out", required=True)
a = p.parse_args()
oc = ObservationConfig(); oc.set_all(False)
env = Environment(MoveArmThenGripper(EndEffectorPoseViaPlanning(collision_checking=False), Discrete()),
                  obs_config=oc, headless=True)
env.launch()
R = lambda v: [round(float(x), 6) for x in v]
out = {}
for t in a.tasks:
    task = env.get_task(task_file_to_task_class(t))
    out[t] = {}
    for sf in sorted(Path(a.seed_root, a.split, t).glob("ep*.pkl"), key=lambda s: int(s.stem[2:])):
        info = pickle.load(open(sf, "rb"))
        task.set_variation(info["variation"])
        task.reset_to_demo(Demo([], random_seed=info["random_seed"]))
        base = task._task.get_base()
        rec = {"variation": info["variation"], "n_keyframes": info["n_keyframes"], "dummies": {}, "shapes": {}}
        for o in base.get_objects_in_tree(object_type=ObjectType.DUMMY):
            par = o.get_parent()
            rec["dummies"][o.get_name()] = {"pose": R(o.get_pose()), "parent": par.get_name() if par else None}
        for o in base.get_objects_in_tree(object_type=ObjectType.SHAPE):
            rec["shapes"][o.get_name()] = R(o.get_pose())
        rec["tip"] = R(env._robot.arm.get_tip().get_pose())
        out[t][int(sf.stem[2:])] = rec
        print(t, sf.stem, info["variation"], flush=True)
env.shutdown()
json.dump(out, open(a.out, "w"))
