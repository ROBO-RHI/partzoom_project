"""Symmetry-aware rotation error of predicted keyposes (offline, held-out demos).

Raw error = geodesic angle between predicted and demonstrated gripper rotation.
Symmetry-aware error = min over orientations that are physically equivalent for
the task: object symmetry about the world vertical axis (square ring / cube 4-fold,
prism 3-fold, star 5-fold, cylinder continuous, moon none) composed with the
2-finger gripper's 180-degree symmetry about its own approach axis.
Quaternions are RLBench's (x, y, z, w).

usage: python partzoom/sym_rot.py eval_logs/offline_sym/<name>.json [...]
"""
import json
import sys
from collections import defaultdict

import numpy as np
from scipy.spatial.transform import Rotation as Rot

SHAPES = ['cube', 'cylinder', 'triangular_prism', 'star', 'moon']
FOLD = {'cube': 4, 'cylinder': 72, 'triangular_prism': 3, 'star': 5, 'moon': 1}


def n_fold(task, var):
    if task == 'insert_onto_square_peg':
        return 4
    if task == 'place_shape_in_shape_sorter':
        return FOLD[SHAPES[var]]
    return 1


def angle(Ra, Rb):
    return np.degrees((Ra.inv() * Rb).magnitude())


def sym_angle(q_pred, q_gt, n):
    Rp, Rg = Rot.from_quat(q_pred), Rot.from_quat(q_gt)
    best = 1e9
    for k in range(n):
        Rw = Rot.from_euler('z', 2 * np.pi * k / n)
        for flip in (0.0, np.pi):
            cand = Rw * Rg * Rot.from_euler('z', flip)
            best = min(best, angle(Rp, cand))
    return best


def analyse(path):
    rows = json.load(open(path))['rows']
    out = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if 'pred' not in r:
            raise SystemExit(f"{path}: rows have no raw poses; rerun offline_eval.py")
        qp, qg = np.array(r['pred'][3:7]), np.array(r['gt'][3:7])
        raw = angle(Rot.from_quat(qp), Rot.from_quat(qg))
        sym = sym_angle(qp, qg, n_fold(r['task'], r['var']))
        for key in (r['task'], 'all'):
            for stage in ('all kf', 'interaction kf' if r['kf'] >= r['T'] // 2 else None):
                if stage:
                    out[(key, stage)]['raw'].append(raw)
                    out[(key, stage)]['sym'].append(sym)
    return out


def main():
    print("| model | task | keyframes | raw rot err ° (mean / median) | symmetry-aware ° (mean / median) | "
          "sym err > 10° | sym err > 20° |")
    print("|---|---|---|---|---|---|---|")
    for path in sys.argv[1:]:
        name = path.split('/')[-1].replace('.json', '')
        res = analyse(path)
        for (task, stage), d in sorted(res.items(), key=lambda x: (x[0][0] == 'all', x[0])):
            raw, sym = np.array(d['raw']), np.array(d['sym'])
            print(f"| {name} | {task.replace('_', ' ')} | {stage} (n={len(raw)}) | "
                  f"{raw.mean():.1f} / {np.median(raw):.1f} | {sym.mean():.1f} / {np.median(sym):.1f} | "
                  f"{100*(sym > 10).mean():.0f}% | {100*(sym > 20).mean():.0f}% |")


if __name__ == '__main__':
    main()
