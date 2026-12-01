"""diag2: split each sort release's object-yaw error into in-hand yaw (from the grasp) and release yaw
(gripper vs the nominal target), for Harsh's release-diagnostic run and the 6a / round-4 rebuilds.

Frames (all twists about world z, both terms in world z so they add):
  expert object  = drop_point @ R0           (R0 = demos' object-in-tip rotation, Harsh's ref)
  nominal tip    = drop_point                (the tip pose that puts a demo-held object in the slot)
  in-hand yaw  h = twist(drop @ R0 -> drop @ R_in)   R_in = actual object-in-tip rotation at the grasp
  release yaw  g = twist(drop @ R0 -> R_tip @ R0)    R_tip = predicted release rotation
  object yaw     = twist(drop @ R0 -> R_tip @ R_in) = h + g (mod 360)
A flipped grasp (gripper turned 180 deg vs the demo grasp) gives h = 180 deg: harmless for the cube (90 | 180),
60 deg off for the prism (180 mod 120), 180 deg off for the moon, unless g compensates (g = -h mod period).
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from partzoom.diag2_expert import M
from partzoom.diag2_sort_release import twist_z, wrap, OBJ_PERIOD, SORT


def split(R_drop, R0, R_in, R_tip):
    h = twist_z(R_drop @ R0, R_drop @ R_in)
    g = twist_z(R_drop @ R0, R_tip @ R0)
    t = twist_z(R_drop @ R0, R_tip @ R_in)
    return h, g, t


def harsh(release, ref, geo, rows_by_ep):
    out = []
    for r in map(json.loads, open(release)):
        o = r["object"]; x = rows_by_ep[r["episode"]]
        if OBJ_PERIOD[o] is None or x["yaw_deg"] is None:
            continue                              # same usability rule as the release table
        R_drop = M(geo[str(r["episode"])]["dummies"][f"{o}_drop_point"]["pose"])[:3, :3]
        h, g, t = split(R_drop, np.array(ref[o]["R0"]), Rot.from_rotvec(r["inhand_rotvec"]).as_matrix(),
                        Rot.from_quat(r["pred_release_pose"][3:7]).as_matrix())
        out.append({"run": "harsh", "episode": r["episode"], "object": o, "success": r["success"], "h": h, "g": g, "t": t,
                    "xy_mm": x["xy_mm"]})
    return out


def rollouts(path, run, ref, geo):
    out = []
    for r in map(json.loads, open(path)):
        o = SORT[r["variation"]]
        ev = r["grasp"]["first_target_grasp"]
        if OBJ_PERIOD[o] is None or ev is None:
            continue
        T_obj = M(r["init_poses"][o]); tw = np.radians(ev.get("obj_turn_since_start_deg", 0.0))
        Rz = np.eye(4); Rz[:2, :2] = [[np.cos(tw), -np.sin(tw)], [np.sin(tw), np.cos(tw)]]
        T_in = np.linalg.inv(M(ev["tip_pose"])) @ T_obj @ Rz
        rel = [k for k, p in enumerate(r["pred_keyposes"]) if k > ev["step"] and p[7] > 0.5]
        if not rel:
            continue
        R_drop = M(geo[str(r["episode"])]["dummies"][f"{o}_drop_point"]["pose"])
        T_tip = M(r["pred_keyposes"][rel[0]][:7])
        T_ref = np.eye(4); T_ref[:3, :3] = ref[o]["R0"]; T_ref[:3, 3] = ref[o]["xyz"]
        d = (T_tip @ T_in)[:3, 3] - (R_drop @ T_ref)[:3, 3]
        h, g, t = split(R_drop[:3, :3], np.array(ref[o]["R0"]), T_in[:3, :3], T_tip[:3, :3])
        out.append({"run": run, "episode": r["episode"], "object": o, "success": r["success"], "h": h, "g": g, "t": t,
                    "xy_mm": float(np.linalg.norm(d[:2]) * 1000), "push_mm": ev["obj_shift_since_start_mm"]})
    return out
