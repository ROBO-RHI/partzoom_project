"""Offline (validation demos, teacher-forced history) yaw error of the predicted gripper pose per keyframe.

Reads eval_logs/offline_sym/<model>.json (rows with task, var, kf, pred, gt quaternions xyzw).
Yaw error is the rotation about the gripper axis between predicted and ground-truth gripper pose,
modulo the effective symmetry of a *gripper* pose holding / approaching the object: the object's
n-fold symmetry combined with the parallel gripper's 180 deg flip (ring, cube 4; prism 6; star 10; moon 2;
cylinder continuous -> excluded). Also prints, from the demos, how much the ground-truth yaw changes
between the pre-grasp keyframe (kf0) and the grasp keyframe (kf1).
usage: python partzoom/offline_kf_yaw.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from partzoom.inhand import yaw_dev  # noqa
from partzoom.regions import SHAPE_NAMES  # noqa

NEFF = {'square_ring': 4, 'cube': 4, 'triangular_prism': 6, 'star': 10, 'moon': 2, 'cylinder': 0}
MODELS = ['released', 'baseline_lr1e5', 'both_lr1e5', 'c2f_lr1e5', 'dart_lr1e5']
TASKS = {'insert_onto_square_peg': [0, 1, 2, 3, 4], 'place_shape_in_shape_sorter': [0, 1, 2, 3]}
R = lambda q: Rot.from_quat(q).as_matrix()  # noqa


def obj(r):
    return 'square_ring' if r['task'] == 'insert_onto_square_peg' else SHAPE_NAMES[r['var']]


def main():
    for task, kfs in TASKS.items():
        print(f"\n## {task}: median |yaw error| of the predicted gripper pose (deg), 90th pct in brackets\n")
        print("| model | " + " | ".join(f"kf{k}" for k in kfs) + " |")
        print("|---|" + "---|" * len(kfs))
        for m in MODELS:
            f = Path(f"eval_logs/offline_sym/{m}.json")
            if not f.exists():
                continue
            rows = [r for r in json.load(open(f))['rows'] if r['task'] == task and NEFF[obj(r)]]
            cells = []
            for k in kfs:
                e = [abs(yaw_dev(R(r['pred'][3:7]), R(r['gt'][3:7]), NEFF[obj(r)])) for r in rows if r['kf'] == k]
                cells.append(f"{np.median(e):.1f} [{np.percentile(e, 90):.1f}]" if e else "–")
            print(f"| `{m}` | " + " | ".join(cells) + " |")
        rows = json.load(open("eval_logs/offline_sym/baseline_lr1e5.json"))['rows']
        by = {}
        for r in rows:
            if r['task'] == task and r.get('seed', 0) == 0 and NEFF[obj(r)]:
                by.setdefault(r['episode'], {})[r['kf']] = r
        d = [abs(yaw_dev(R(v[1]['gt'][3:7]), R(v[0]['gt'][3:7]), NEFF[obj(v[0])])) for v in by.values() if 0 in v and 1 in v]
        print(f"\nDemos: ground-truth yaw change pre-grasp (kf0) -> grasp (kf1): median {np.median(d):.2f}, "
              f"max {np.max(d):.2f} deg (n={len(d)})")


if __name__ == "__main__":
    main()
