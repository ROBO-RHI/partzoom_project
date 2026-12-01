"""diag2: expert keyposes for insert peg and sort shape as rigid functions of the scene.

Poses are 7-vectors xyz + quat xyzw (RLBench convention). Keyframes (checked against val demos
by diag2_validate.py):
  insert: k0 approach (wp0, open), k1 grasp (wp1, close), k2 lift (wp2), k3 above pillar (wp3), k4 release (wp4, open)
          wp0-2 are attached to the ring, wp3-4 to success_centre (on the chosen pillar).
  sort:   k0 approach (wp0, open), k1 grasp (wp1 = <shape>_grasp_point, close), k2 lift (wp2),
          k3 above slot (wp3), k4 release (wp4 = <shape>_drop_point, open)
"""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

SHAPES = ["cube", "cylinder", "triangular_prism", "star", "moon"]
TARGET = {"insert_onto_square_peg": lambda v: "square_ring", "place_shape_in_shape_sorter": lambda v: SHAPES[v]}
OPEN = [1, 0, 0, 0, 1]
PHASE = ["approach", "grasp", "lift", "transport", "release"]


def M(p):
    m = np.eye(4); m[:3, :3] = Rot.from_quat(p[3:7]).as_matrix(); m[:3, 3] = p[:3]; return m


def P(m):
    return np.concatenate([m[:3, 3], Rot.from_matrix(m[:3, :3]).as_quat()])


def scene_frames(task, rec):
    """Return (target object name, {wp_i: (frame, rel)}) where wp_i world = frame_pose @ rel.
    frame is 'obj' (moves with the target object) or 'world' (fixed)."""
    d = {k: M(v["pose"]) for k, v in rec["dummies"].items()}
    v = rec["variation"]; obj = TARGET[task](v)
    To = M(rec["shapes"][obj])
    if task == "insert_onto_square_peg":
        wp = {i: d[f"waypoint{i}"] for i in range(5)}
    else:
        g, dp = d[f"{obj}_grasp_point"], d[f"{obj}_drop_point"]
        r0 = np.linalg.inv(d["waypoint1"]) @ d["waypoint0"]; r2 = np.linalg.inv(d["waypoint1"]) @ d["waypoint2"]
        r3 = np.linalg.inv(d["waypoint4"]) @ d["waypoint3"]
        wp = {0: g @ r0, 1: g, 2: g @ r2, 3: dp @ r3, 4: dp}
    inv = np.linalg.inv(To)
    return obj, {i: (("obj", inv @ wp[i]) if i <= 2 else ("world", wp[i])) for i in range(5)}


def expert_pose(frames, i, T_obj):
    kind, rel = frames[i]
    return T_obj @ rel if kind == "obj" else rel


def pos_err(a, b):
    return float(np.linalg.norm(np.asarray(a)[:3] - np.asarray(b)[:3]))


def yaw_err(qa, qb, period=None):
    """Twist about world z between two tool orientations (deg), wrapped to the symmetry period."""
    Ra, Rb = Rot.from_quat(qa).as_matrix(), Rot.from_quat(qb).as_matrix()
    rel = Ra.T @ Rb
    tw = np.degrees(np.arctan2(rel[1, 0] - rel[0, 1], rel[0, 0] + rel[1, 1]))
    if period:
        tw = (tw + period / 2) % period - period / 2
    return float(tw)


def tilt_err(qa, qb):
    za, zb = Rot.from_quat(qa).as_matrix()[:, 2], Rot.from_quat(qb).as_matrix()[:, 2]
    return float(np.degrees(np.arccos(np.clip(za @ zb, -1, 1))))


# ---- per-step reconstruction from a rollout record (no simulator) ---------------------------------
PERIOD = {"cube": 90.0, "cylinder": None, "triangular_prism": 60.0, "star": 36.0, "moon": 180.0, "square_ring": 90.0}


def twist_deg(R_ref, R):
    """Same definition as grasp_metrics.twist_tilt_deg: twist of R about R_ref's own z axis."""
    x, y, z, w = Rot.from_matrix(R_ref.T @ R).as_quat()
    return float((np.degrees(2 * np.arctan2(z, w)) + 180.0) % 360.0 - 180.0)


def wrapd(a, p):
    return a if p is None else float((a + p / 2.0) % p - p / 2.0)


def Rz_local(T, deg):
    m = np.eye(4); m[:3, :3] = Rot.from_euler("z", deg, degrees=True).as_matrix()
    return T @ m


def reconstruct(task, rec, geo):
    """Per-step comparison of the policy's predicted keyposes with the expert's next keypose from the
    reconstructed simulator state. Returns a list of step dicts.

    State before step t: tip = previous predicted keypose (executed ~exactly, RESULTS R4), gripper open =
    previous prediction's flag, target held = after a logged close event that held the target, until a
    prediction opens the gripper. Object pose: logged initial pose, turned by the logged turn at each
    close (the shift is logged only as a magnitude and is reported, not applied). After a release the
    object is placed where the hand left it (xy + yaw; z back to its initial height) - an estimate.
    Expert candidates: not held -> approach k0 / grasp k1 from the current object pose;
    held -> lift k2 (actual grasp tip raised to the expert lift height), transport k3 and release k4
    computed so the OBJECT reaches the expert's object pose given the actual in-hand offset.
    """
    obj, fr = scene_frames(task, geo)
    per = PERIOD[obj]
    T_obj = M(rec["init_poses"][obj])
    rel = {i: fr[i][1] for i in range(3)}                 # tip-in-object for k0-2
    T_obj_tip_demo = np.linalg.inv(rel[1])                # object in tip frame for an ideal grasp
    lift_dz = rel[2][2, 3] - rel[1][2, 3]
    obj_goal = {k: fr[k][1] @ T_obj_tip_demo for k in (3, 4)}   # world object pose at k3/k4 in the demo
    ev = {e["step"]: e for e in rec["grasp"]["events"]}
    preds = [np.asarray(p, float) for p in rec["pred_keyposes"]]
    held, T_obj_tip, T_grasp_tip, z0, hold_unc = False, None, None, T_obj[2, 3], None
    released_once = False
    out = []
    for t, p in enumerate(preds):
        Tp = M(p[:7]); popen = p[7] > 0.5
        cands = {}
        if not held:
            cands = {0: T_obj @ rel[0], 1: T_obj @ rel[1]}
        else:
            lift = T_grasp_tip.copy(); lift[2, 3] += lift_dz
            inv = np.linalg.inv(T_obj_tip)
            cands = {2: lift, 3: obj_goal[3] @ inv, 4: obj_goal[4] @ inv}
            if popen:
                cands = {4: cands[4]}                       # opening while holding = a release
        errs = {}
        for k, Te in cands.items():
            d = Tp[:3, 3] - Te[:3, 3]
            yraw = twist_deg(Te[:3, :3], Tp[:3, :3])
            yaw = None if per is None else wrapd(yraw, per)
            errs[k] = {"xy_mm": float(np.linalg.norm(d[:2]) * 1000), "dz_mm": float(d[2] * 1000), "yaw": yaw,
                       "yaw_raw": yraw, "exp_open": OPEN[k]}
        row = {"t": t, "held_before": held, "obj_unc_mm": (hold_unc if held else None), "open": bool(popen), "pred": p.tolist(), "errs": errs,
               "event": ev.get(t)}
        out.append(row)
        # ---- state update after executing step t
        e = ev.get(t)
        if e is not None:
            if not held and not released_once:
                T_obj = Rz_local(M(rec["init_poses"][obj]), e.get("obj_turn_since_start_deg", 0.0))
            if not held:
                # object xy is known only to within the logged shift; record that bound for the steps
                # leading up to this close (the push happened somewhere before it)
                for r_ in out:
                    if r_.get("obj_unc_mm") is None and not r_.get("after_release"):
                        r_["obj_unc_mm"] = e["obj_shift_since_start_mm"]
            if e["target_grasped"] and not held:
                T_tip = M(e["tip_pose"])
                if released_once or e["obj_shift_since_start_mm"] > e["dist_xy_mm"]:
                    # pushed more than the grasp offset: place the object at the tip-implied pose
                    # (ideal grasp position, exact reconstructed yaw); xy error <= logged dist_xy
                    T_imp = T_tip @ T_obj_tip_demo
                    T_obj = T_obj.copy(); T_obj[:3, 3] = T_imp[:3, 3]
                    unc = e["dist_xy_mm"]
                else:
                    unc = e["obj_shift_since_start_mm"]
                T_obj_tip = np.linalg.inv(T_tip) @ T_obj
                T_grasp_tip, held = T_tip, True
                row["grasp_rec"] = {"yaw": None if per is None else wrapd(twist_deg((T_obj @ rel[1])[:3, :3], T_tip[:3, :3]), per),
                                    "xy_mm": float(np.linalg.norm((T_tip[:3, 3] - (T_obj @ rel[1])[:3, 3])[:2]) * 1000),
                                    "logged_yaw": e.get("yaw_err_deg"), "logged_xy_mm": e["dist_xy_mm"],
                                    "shift_mm": e["obj_shift_since_start_mm"], "inhand_unc_mm": unc}
                hold_unc = unc
        elif held and popen:
            T_obj = Tp @ T_obj_tip                            # released: object left where the hand put it
            T_obj[2, 3] = z0
            held = False; row["released"] = True; released_once = True
        row["after_release"] = released_once and not row.get("released", False)
    return obj, per, out
