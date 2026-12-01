"""diag2: wrong-from-start vs drift-without-recovery for baseline_lr1e5 failures -> results/diag2/start_vs_drift.md

usage (from code/): python partzoom/diag2_start_vs_drift.py
No simulator. For every predicted keypose, the expert's keypose from the reconstructed simulator state
(diag2_expert.reconstruct: grasp from the current object pose; lift / transport / release that compensate the
actual in-hand offset). Runs: round-6a control (primary), round 4 and this machine's migration rerun
(insert only) as replications.

A step is ON when the prediction is within tolerance of the nearest expert candidate for the current state:
  position: 3D distance <= POS_MM
  yaw:      |twist| <= period/8, using the grasp period (object + parallel gripper) before the grasp and the
            placement period (object alone) while holding; the cylinder has no yaw
  gripper:  the open/close flag equals the expert's at that keyframe
Judged steps: from step 0 up to and including the first release while holding the target. After that the
object pose is only estimated (it fell where the hand left it), so later steps are described, not judged.
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from partzoom.diag2_expert import PHASE, M, reconstruct, scene_frames, twist_deg, wrapd  # noqa

H = Path.home() / "work/from_harsh/ishita_work"
RUNS = {"6a": H / "results/rollouts_diag/control", "r4": H / "results/rollouts_yaw/baseline_lr1e5",
        "migrate": H / "code/eval_logs/partzoom/migrate/control"}
TASKS = ["insert_onto_square_peg", "place_shape_in_shape_sorter"]
GEO = H / "results/diag2/geometry_test.json"
OUT = H / "results/diag2"
GRASP_P = {"square_ring": 90.0, "cube": 90.0, "cylinder": None, "triangular_prism": 60.0, "star": 36.0, "moon": 180.0}
PLACE_P = {"square_ring": 90.0, "cube": 90.0, "cylinder": None, "triangular_prism": 120.0, "star": 72.0, "moon": 360.0}
DROP_YAW = {"cube": 4.0, "triangular_prism": 4.5, "moon": 75.0}          # Ishita's drop test (sort release)
NAME = {"square_ring": "ring", "cube": "cube", "cylinder": "cylinder", "triangular_prism": "prism", "star": "star", "moon": "moon"}
SHAPES = ["cube", "cylinder", "triangular_prism", "star", "moon"]
POS_MM = 10.0


def judge(obj, row, tol):
    """Nearest expert candidate and whether the prediction is within tolerance."""
    best = None
    for k, e in row["errs"].items():
        d = float(np.hypot(e["xy_mm"], e["dz_mm"]))
        if best is None or d < best[1]:
            best = (k, d, e)
    k, d, e = best
    held = row["held_before"]
    per = (PLACE_P if held else GRASP_P)[obj]
    yaw = None if per is None else wrapd(e["yaw_raw"], per)
    ytol = tol["yaw"](obj, held, per)
    why = []
    if d > tol["pos"](obj, held):
        why.append("pos")
    if yaw is not None and ytol is not None and abs(yaw) > ytol:
        why.append("yaw")
    if int(row["open"]) != e["exp_open"]:
        why.append("gripper")
    unc = row.get("obj_unc_mm") or 0.0
    uncertain = why == ["pos"] and d - unc <= tol["pos"](obj, held)
    return {"t": row["t"], "k": k, "phase": PHASE[k], "pos_mm": d, "yaw": yaw, "open": row["open"], "held": held,
            "on": not why, "why": why, "uncertain": uncertain}


TOL = {
    "primary": {"pos": lambda o, h: POS_MM, "yaw": lambda o, h, p: None if p is None else p / 8},
    "yaw P/4": {"pos": lambda o, h: POS_MM, "yaw": lambda o, h, p: None if p is None else p / 4},
    "pos 20 mm": {"pos": lambda o, h: 20.0, "yaw": lambda o, h, p: None if p is None else p / 8},
    # sort only: drop-test yaw while holding (cube 4, prism 4.5, moon 75, star free); P/8 before the grasp
    "drop-test yaw (sort)": {"pos": lambda o, h: POS_MM,
                             "yaw": lambda o, h, p: (DROP_YAW.get(o) if o in SHAPES else p / 8) if h else (None if p is None else p / 8)},
}


def poses(rec):
    return [(M(p[:7]), p[7] > 0.5) for p in rec["pred_keyposes"]]


def tail(rec, start, geo, task, obj):
    """Describe predictions from step `start` to the end: repeat / oscillate / wander, plus where they are."""
    P = poses(rec)[start:]
    if len(P) < 2:
        return {"label": "ends", "n": len(P)}
    xyz = np.array([T[:3, 3] for T, _ in P]); op = [o for _, o in P]
    yaw = np.array([twist_deg(P[0][0][:3, :3], T[:3, :3]) for T, _ in P])
    dxy = np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1) * 1000
    dz = np.diff(xyz[:, 2]) * 1000
    dyaw = np.abs((np.diff(yaw) + 180) % 360 - 180)
    toggles = sum(a != b for a, b in zip(op[:-1], op[1:]))
    same = (dxy < 10) & (np.abs(dz) < 15) & (dyaw < 5) & np.array([a == b for a, b in zip(op[:-1], op[1:])])
    big = dz[np.abs(dz) >= 30]
    zrev = sum(np.sign(a) != np.sign(b) for a, b in zip(big[:-1], big[1:]))
    spread_xy = float(np.max(np.linalg.norm(xyz[:, :2] - xyz[0, :2], axis=1)) * 1000)
    if toggles >= 2:
        label = "oscillate: gripper open/close"
    elif zrev >= 2:
        label = "oscillate: up and down"
    elif same.mean() >= 0.75:
        label = "repeat: same pose"
    else:
        label = "wander"
    # where: nearest landmark to the tail's median xy
    g = geo[task][str(rec["episode"])]
    c = np.median(xyz[:, :2], axis=0)
    if task == "insert_onto_square_peg":
        tgt = np.array(g["dummies"]["success_centre"]["pose"][:2])
        marks = {"target pillar": tgt}
        for i in range(3):
            q = np.array(g["shapes"][f"pillar{i}"]["pose"][:2] if isinstance(g["shapes"][f"pillar{i}"], dict) else g["shapes"][f"pillar{i}"][:2])
            if np.linalg.norm(q - tgt) > 0.02:
                marks[f"other pillar"] = marks.get("other pillar", []) + [q]
    else:
        marks = {"target slot": np.array(g["dummies"][f"{obj}_drop_point"]["pose"][:2])}
        marks["other slot"] = [np.array(g["dummies"][f"{s}_drop_point"]["pose"][:2]) for s in SHAPES if s != obj]
    best = ("elsewhere", 0.03)
    for name, q in marks.items():
        for qq in (q if isinstance(q, list) else [q]):
            dd = float(np.linalg.norm(c - qq))
            if dd < best[1]:
                best = (name, dd)
    return {"label": label, "n": len(P), "toggles": toggles, "z_reversals": int(zrev), "frac_same": float(same.mean()),
            "xy_spread_mm": spread_xy, "z_range_mm": float(np.ptp(xyz[:, 2]) * 1000), "where": best[0],
            "open_frac": float(np.mean(op))}


def analyse(task, rec, geo, tol):
    obj, per, out = reconstruct(task, rec, geo[task][str(rec["episode"])])
    rel = next((r["t"] for r in out if r.get("released") and r["held_before"]), None)
    last = rel if rel is not None else len(out) - 1
    J = [judge(obj, r, tol) for r in out[:last + 1]]
    on = [j["on"] for j in J]
    first_off = next((j for j in J if not j["on"]), None)
    if first_off is None:
        cls = "never off"
    elif first_off["t"] == 0:
        cls = "wrong from start"
    elif any(on[first_off["t"]:]):
        cls = "off, then recovered"
    else:
        cls = "drift without recovery"
    # tail = what the policy predicts after its (first) release; with no release, after the first off step
    tstart = rel + 1 if rel is not None else (first_off["t"] + 1 if first_off is not None else len(out))
    # held steps: yaw vs the demo's nominal tip pose (ignores the actual grip) next to the compensating one
    _, fr = scene_frames(task, geo[task][str(rec["episode"])])
    per_p = PLACE_P[obj]
    for j, r in zip(J, out):
        if j["held"] and j["k"] in (3, 4) and per_p is not None:
            j["yaw_vs_nominal"] = wrapd(twist_deg(fr[j["k"]][1][:3, :3], M(r["pred"][:7])[:3, :3]), per_p)
    grasp = next((r["grasp_rec"] for r in out if "grasp_rec" in r), None)
    return {"task": task, "episode": rec["episode"], "variation": rec["variation"], "object": obj, "success": rec["success"],
            "fail_type": rec.get("fail_type"), "class": cls, "released_at": rel, "judged": J,
            "first_off": first_off, "tail": tail(rec, tstart, geo, task, obj), "grasp": grasp,
            "n_steps": len(out)}


def load(run, task):
    p = RUNS[run] / f"{task}.jsonl"
    return [json.loads(l) for l in open(p)] if p.exists() else None


def main():
    geo = json.load(open(GEO))
    res = {}
    for run in RUNS:
        for task in TASKS:
            R = load(run, task)
            if R is None:
                continue
            for tn, tol in TOL.items():
                if tn.endswith("(sort)") and task != "place_shape_in_shape_sorter":
                    continue
                res[(run, task, tn)] = [analyse(task, r, geo, tol) for r in R]
    json.dump({"|".join(k): v for k, v in res.items() if k[2] == "primary"}, open(OUT / "start_vs_drift.json", "w"), indent=0, default=float)
    return res


if __name__ == "__main__":
    res = main()
    for k, v in res.items():
        F = [a for a in v if not a["success"]]; S = [a for a in v if a["success"]]
        print(k, "F", dict(collections.Counter(a["class"] for a in F)), "S", dict(collections.Counter(a["class"] for a in S)))
