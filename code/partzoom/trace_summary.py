"""Summarise grasp_trace.py: is the grasp yaw error a prediction error or the object being disturbed?

usage: python partzoom/trace_summary.py <task>
"""
import json
import sys

import numpy as np


def main(task):
    T = [json.loads(l) for l in open(f"eval_logs/comp/trace_{task}.jsonl")]
    groups = {"all": [t for t in T if t["object"] != "cylinder"]}
    if task == "place_shape_in_shape_sorter":
        for s in sorted({t["object"] for t in T} - {"cylinder"}):
            groups[s] = [t for t in T if t["object"] == s]
    print(f"## {task}: {len(T)} scenes (cylinder excluded: continuous symmetry)\n")
    print("| object | n grasped | commanded grasp |yaw| median [p90] | commanded pre-grasp |yaw| median | "
          "|grasp − pre-grasp| median | object rotation before the fingers close, median (max) | tip vs command median |")
    print("|---|---|---|---|---|---|---|")
    for g, ts in groups.items():
        ts = [t for t in ts if t["steps"][-1]["grasp"]]
        gs = [t["steps"][-1] for t in ts]
        pre = [t["steps"][-2] for t in ts if len(t["steps"]) >= 2]
        iy = np.abs([x["intended_yaw"] for x in gs])
        py = np.abs([x["intended_yaw"] for x in pre])
        dd = [abs((t["steps"][-1]["intended_yaw"] - t["steps"][-2]["intended_yaw"] + 180) % 360 - 180)
              for t in ts if len(t["steps"]) >= 2]
        orot = np.abs([x.get("obj_rot_during_arm_move", np.nan) for x in gs]
                      + [x["obj_rot_during_step"] for t in ts for x in t["steps"][:-1]])
        tvc = np.abs([x.get("tip_vs_cmd_yaw", np.nan) for x in gs])
        print(f"| {g} | {len(ts)} | {np.median(iy):.1f} [{np.percentile(iy, 90):.1f}] | {np.median(py):.1f} | "
              f"{np.median(dd):.1f} | {np.nanmedian(orot):.2f} ({np.nanmax(orot):.2f}) | {np.nanmedian(tvc):.2f} |")


if __name__ == "__main__":
    main(*sys.argv[1:])
