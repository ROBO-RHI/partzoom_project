"""Is the pre-grasp (kf0) yaw error sampling noise or a per-scene bias?

Uses the offline pose dumps (eval_logs/offline_sym/<model>.json: 2 seeds per held-out demo, teacher-forced).
For kf0 it reports, per task: the median |yaw error| of one sample; the median |yaw error| of the symmetric circular
mean of the 2 samples (what averaging diffusion samples at test time would give); and the median yaw difference
between the 2 samples. If averaging does not reduce the error, an ensemble is no fix.
Yaw error is modulo the effective symmetry (offline_kf_yaw.NEFF; cylinder excluded).
usage: python partzoom/kf0_seed_spread.py [model ...]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from partzoom.inhand import yaw_dev  # noqa
from partzoom.offline_kf_yaw import NEFF, R, obj  # noqa


def main(models):
    print("| model | task | demos | one sample | mean of 2 samples | sample-to-sample difference |")
    print("|---|---|---|---|---|---|")
    for m in models:
        rows = json.load(open(f"eval_logs/offline_sym/{m}.json"))["rows"]
        for task in ["insert_onto_square_peg", "place_shape_in_shape_sorter"]:
            by = {}
            for r in rows:
                if r["task"] == task and r["kf"] == 0 and NEFF[obj(r)]:
                    by.setdefault(r["episode"], []).append(r)
            one, avg, diff = [], [], []
            for rs in by.values():
                n = NEFF[obj(rs[0])]
                s = [yaw_dev(R(r["pred"][3:7]), R(r["gt"][3:7]), n) for r in rs]
                one += [abs(x) for x in s]
                avg.append(abs(np.degrees(np.angle(np.mean(np.exp(1j * n * np.radians(s))))) / n))
                diff.append(abs(yaw_dev(R(rs[0]["pred"][3:7]), R(rs[1]["pred"][3:7]), n)))
            print(f"| `{m}` | {task} | {len(by)} | {np.median(one):.1f} | {np.median(avg):.1f} | {np.median(diff):.1f} |")


if __name__ == "__main__":
    main(sys.argv[1:] or ["released", "baseline_lr1e5"])
