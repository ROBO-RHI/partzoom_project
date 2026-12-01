"""diag2: sort-shape release errors vs the slot, from Harsh's release-diagnostic run of baseline_lr1e5.

Inputs (no simulator):
  --release  eval_logs/diag/release_baseline_lr1e5_place_shape_in_shape_sorter.jsonl (Harsh, 2026-11-28):
             per episode the first release while holding the target: predicted release pose, tip/object
             position at release, object-in-tip offset at grasp (xyz + rotvec) and at release (xyz),
             drop-point target, final object position minus target.
  --ref      eval_logs/comp/ref_place_shape_in_shape_sorter.json: expert object-in-tip pose per shape
             measured on demos (R0, xyz).
  --geometry results/diag2/geometry_test.json: drop-point pose per test scene (diag2_geometry.py).
Expert object pose at release = drop_point @ ref (the object where the demo's hand puts it).
  --log      that run's eval log: planner retries ("Too far away") at the release step.
Errors: xy (mm) and height (mm, object minus expert) of the object at release; yaw = twist of the
object about world z vs the expert object, wrapped to the object's own symmetry period 360/n
(cube 90, prism 120, star 72, moon 360; cylinder none). Object orientation at release = predicted
tip rotation @ grasp-time in-hand rotation; not computed when the tip missed the predicted pose by
> 5 mm or the object moved > 5 mm in the hand between grasp and release.
"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from partzoom.diag2_expert import M

OBJ_PERIOD = {"cube": 90.0, "cylinder": None, "triangular_prism": 120.0, "star": 72.0, "moon": 360.0}


def twist_z(Ra, Rb):
    """Rotation about world z taking Ra's x axis projection to Rb's (both objects upright)."""
    R = Rb @ Ra.T
    return float(np.degrees(np.arctan2(R[1, 0] - R[0, 1], R[0, 0] + R[1, 1])))


def wrap(a, p):
    return None if p is None else float((a + p / 2) % p - p / 2)


def retries(log):
    """eval-log 'Too far away' retries per episode: {ep: [(step_id, pos_m, quat_dist)]}. The log's step id
    is release_step - 1 (checked: its pos miss equals the logged tip miss at release)."""
    pend, out = [], {}
    for l in open(log):
        m = re.match(r"Too far away \(pos: ([\d.]+), rot: ([\d.]+), step: (\d+)\)", l)
        if m:
            pend.append((int(m[3]), float(m[1]), float(m[2]))); continue
        m = re.match(r"ep(\d+) var", l)
        if m:
            out[int(m[1])], pend = pend, []
    return out


def quat_dist_deg(d):
    """Rotation angle from the Euclidean distance of two unit quaternions, sign-agnostic (2.0 = q vs -q)."""
    d = min(d, float(np.sqrt(max(0.0, 4 - d * d))))
    return float(np.degrees(4 * np.arcsin(d / 2)))


def rows(release, ref, geo, retr):
    out = []
    for r in map(json.loads, open(release)):
        o = r["object"]; g = geo[str(r["episode"])]
        T_drop = M(g["dummies"][f"{o}_drop_point"]["pose"])
        T_ref = np.eye(4); T_ref[:3, :3] = np.array(ref[o]["R0"]); T_ref[:3, 3] = ref[o]["xyz"]
        T_exp = T_drop @ T_ref
        obj = np.array(r["obj_at_release_xyz_mm"]) / 1000
        tip = np.array(r["tip_at_release_xyz_mm"]) / 1000
        tip_miss = float(np.linalg.norm(tip - np.array(r["pred_release_pose"][:3])) * 1000)
        slip = float(np.linalg.norm(np.array(r["inhand_at_release_xyz_mm"]) - np.array(r["inhand_xyz_mm"])))
        rs = [x for x in retr.get(r["episode"], []) if x[0] == r["release_step"] - 1]
        stall_mm = rs[-1][1] * 1000 if rs else 0.0
        stall_rot = quat_dist_deg(rs[-1][2]) if rs else 0.0
        yaw = None
        # orientation is usable when the arm reached the predicted pose, or stalled short of it in
        # position only (rotation miss <= 3 deg); not when the object slipped in the hand
        if slip <= 5 and (tip_miss <= 5 or (abs(stall_mm - tip_miss) <= 5 and stall_rot <= 3)) and OBJ_PERIOD[o] is not None:
            R_obj = Rot.from_quat(r["pred_release_pose"][3:7]).as_matrix() @ Rot.from_rotvec(r["inhand_rotvec"]).as_matrix()
            yaw = wrap(twist_z(T_exp[:3, :3], R_obj), OBJ_PERIOD[o])
        d = obj - T_exp[:3, 3]
        f = np.array(r["final_obj_minus_target_mm"])
        out.append({"episode": r["episode"], "object": o, "success": r["success"], "release_step": r["release_step"],
                    "xy_mm": float(np.linalg.norm(d[:2]) * 1000), "dx_mm": float(d[0] * 1000), "dy_mm": float(d[1] * 1000),
                    "dz_mm": float(d[2] * 1000), "yaw_deg": yaw, "tip_miss_mm": tip_miss, "slip_mm": slip,
                    "stall_mm": stall_mm, "stall_rot_deg": stall_rot,
                    "tilt_deg": r["obj_at_release_tilt_deg"], "touching": r["obj_touching_target_at_release"],
                    "final_xy_mm": float(np.linalg.norm(f[:2])), "final_dz_mm": float(f[2])})
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    H = Path.home() / "work/from_harsh"
    p.add_argument("--release", default=str(H / "eval_logs/diag/release_baseline_lr1e5_place_shape_in_shape_sorter.jsonl"))
    p.add_argument("--ref", default=str(H / "eval_logs/comp/ref_place_shape_in_shape_sorter.json"))
    p.add_argument("--log", default=str(H / "logs_partzoom/diag_release_place_shape_in_shape_sorter.log"))
    p.add_argument("--geometry", default="../results/diag2/geometry_test.json")
    p.add_argument("--out", default="../results/diag2/sort_release_rows.json")
    a = p.parse_args()
    R = rows(a.release, json.load(open(a.ref)), json.load(open(a.geometry))["place_shape_in_shape_sorter"], retries(a.log))
    json.dump(R, open(a.out, "w"), indent=0)
    print("wrote", a.out, len(R))


def rows_from_rollouts(rollouts, ref, geo):
    """Release errors for runs without release logging (round 6a / round 4 rollouts): object pose at
    release = predicted release pose @ object-in-tip at the first target grasp (tip pose logged at the
    close; object = logged initial pose turned by the logged turn). Assumes the arm reached the
    predicted pose (stalls are vertical, so xy and yaw are unaffected) and no slip in the hand."""
    out = []
    for r in map(json.loads, open(rollouts)):
        o = SORT[r["variation"]]; g = geo[str(r["episode"])]
        ev = r["grasp"]["first_target_grasp"]
        if ev is None:
            continue
        T_obj = M(r["init_poses"][o])
        tw = np.radians(ev.get("obj_turn_since_start_deg", 0.0))
        Rz = np.eye(4); Rz[:2, :2] = [[np.cos(tw), -np.sin(tw)], [np.sin(tw), np.cos(tw)]]
        T_obj = T_obj @ Rz
        T_in = np.linalg.inv(M(ev["tip_pose"])) @ T_obj
        rel = [k for k, p in enumerate(r["pred_keyposes"]) if k > ev["step"] and p[7] > 0.5]
        if not rel:
            continue
        T_rel = M(r["pred_keyposes"][rel[0]][:7]) @ T_in
        T_ref = np.eye(4); T_ref[:3, :3] = np.array(ref[o]["R0"]); T_ref[:3, 3] = ref[o]["xyz"]
        T_exp = M(g["dummies"][f"{o}_drop_point"]["pose"]) @ T_ref
        d = T_rel[:3, 3] - T_exp[:3, 3]
        yaw = wrap(twist_z(T_exp[:3, :3], T_rel[:3, :3]), OBJ_PERIOD[o]) if OBJ_PERIOD[o] else None
        out.append({"episode": r["episode"], "object": o, "success": r["success"], "release_step": rel[0],
                    "xy_mm": float(np.linalg.norm(d[:2]) * 1000), "dz_mm": float(d[2] * 1000), "yaw_deg": yaw,
                    "push_mm": ev["obj_shift_since_start_mm"]})
    return out


SORT = ["cube", "cylinder", "triangular_prism", "star", "moon"]


ORDER = ["cube", "cylinder", "triangular_prism", "star", "moon"]


def envelope(harsh_rows, pooled_rows):
    """Stand-in tolerance per shape (NO drop test exists): the largest xy and |yaw| error at release among
    successful episodes. Clean successes only: Harsh's run without slip > 5 mm or a tip miss > 40 mm;
    6a / round-4 rebuilds with a pre-grasp push <= 3 mm; release within 50 mm of the slot in both (a shape
    released further away that still 'succeeded' went in through another opening). If the successes span
    the whole symmetry period in yaw, the yaw bound is None (yaw never rules a release out)."""
    env = {}
    for o in ORDER:
        S = [r for r in harsh_rows if r["success"] and r["object"] == o and r["slip_mm"] <= 5 and r["tip_miss_mm"] <= 40 and r["xy_mm"] < 50]
        S += [r for r in pooled_rows if r["success"] and r["object"] == o and r["push_mm"] <= 3 and r["xy_mm"] < 50]
        xy = [r["xy_mm"] for r in S]; yw = [abs(r["yaw_deg"]) for r in S if r["yaw_deg"] is not None]
        p = OBJ_PERIOD[o]
        span = p is not None and len(yw) > 0 and max(yw) > 0.8 * p / 2
        env[o] = {"n": len(S), "n_yaw": len(yw), "xy_max": max(xy) if xy else None, "xy_p90": float(np.percentile(xy, 90)) if xy else None,
                  "yaw_max": None if (p is None or span or not yw) else max(yw),
                  "yaw_p90": None if (p is None or span or not yw) else float(np.percentile(yw, 90)),
                  "yaw_spans_period": bool(span), "yaw_values": sorted(round(v, 1) for v in yw)}
    return env


def classify(r, env, use="max"):
    e = env[r["object"]]
    if r["slip_mm"] > 10 and r["xy_mm"] > 50:
        return "lost: slipped from the hand before release"
    if r["tip_miss_mm"] > 40:
        return "lost: planner miss, released elsewhere"
    xy_t, yaw_t = e[f"xy_{use}"], e[f"yaw_{use}"]
    pos = r["xy_mm"] > xy_t
    if OBJ_PERIOD[r["object"]] is None or yaw_t is None:
        ang = False                      # no yaw (cylinder) or successes span the full period
    elif r["yaw_deg"] is None:
        return "position (yaw unknown)" if pos else "undetermined (yaw unknown)"
    else:
        ang = abs(r["yaw_deg"]) > yaw_t
    return {(True, True): "both", (True, False): "angle-only", (False, True): "position-only", (False, False): "neither"}[(ang, pos)]


def ended(r):
    dz, xy = r["final_dz_mm"], r["final_xy_mm"]
    if dz <= -200:
        return "off the table"
    if dz <= -100:
        return "table level, beside the sorter" if xy > 50 else "inside the sorter (not detected)"
    if dz <= -20:
        return "partly inside the slot"
    return "on the sorter top, over its slot" if xy <= 30 else "on the sorter top, off its slot"


# Drop-test tolerances (Ishita's drop test, run on the previous machine; not in this copy): xy tolerance (mm)
# at release heights 2.7 / 3 / 14.8 mm above the slot, and yaw (deg, +-; None = free).
DROP_HEIGHTS_MM = (2.7, 3.0, 14.8)
DROP = {"cube": {"xy": (1, 1, 0), "yaw": 4.0}, "triangular_prism": {"xy": (1, 2, 1), "yaw": 4.5},
        "cylinder": {"xy": (11, 9, 11), "yaw": None}, "star": {"xy": (8, 10, 8), "yaw": None},
        "moon": {"xy": (16, 16, 16), "yaw": 75.0}}


def classify_drop(r, mode="strict"):
    """Class against the drop-test tolerances. The three test heights are not mapped onto the logged release
    heights, so the xy tolerance is the strictest (min) or the most lenient (max) of the three."""
    if r["slip_mm"] > 10 and r["xy_mm"] > 50:
        return "lost: slipped from the hand before release"
    if r["tip_miss_mm"] > 40:
        return "lost: planner miss, released elsewhere"
    d = DROP[r["object"]]
    pos = r["xy_mm"] > (min(d["xy"]) if mode == "strict" else max(d["xy"]))
    if d["yaw"] is None:
        ang = False
    elif r["yaw_deg"] is None:
        return "position (yaw unknown)" if pos else "undetermined (yaw unknown)"
    else:
        ang = abs(r["yaw_deg"]) > d["yaw"]
    return {(True, True): "both", (True, False): "angle-only", (False, True): "position-only", (False, False): "neither"}[(ang, pos)]
