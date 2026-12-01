"""Grasp-yaw metric for closed-loop rollouts (insert peg, sort shape).

At every step where the gripper goes from open to closed, compare the gripper's
yaw with the yaw of the task's demonstration grasp frame, modulo symmetry:

  reference frame  sort shape : <shape>_grasp_point  (dummy rigidly attached to the shape)
                   insert peg : waypoint1            (child of square_ring, 'close_gripper()')
  Both frames point their z axis straight down, like the gripper tip at a demo grasp,
  so the demonstration grasp gives an error of ~0 (checked by check_grasp_metric.py).

  yaw error = twist of R_ref^T R_tip about the reference z axis (swing-twist
  decomposition), wrapped to [-P/2, P/2), with symmetry period
  P = 360 / lcm(n_object, 2): n_object is the object's rotational symmetry about the
  vertical axis (measured from the meshes) and 2 is the parallel-jaw gripper's
  180-degree symmetry. The cylinder has no defined yaw and is skipped.

The reference pose is expressed in the object's frame once, at episode start, so it
keeps tracking the object if the object is pushed or carried.
"""
from math import gcd

import numpy as np
from scipy.spatial.transform import Rotation

from pyrep.const import ObjectType
from pyrep.objects.object import Object

SORT_SHAPES = ['cube', 'cylinder', 'triangular_prism', 'star', 'moon']
# rotational symmetry order about the vertical axis; None = continuous (yaw undefined).
# Measured from the CoppeliaSim meshes: cube 4, ring 4, prism 3, star 5 (tips 72+-0.6 deg
# apart, slightly irregular mesh), moon 1, cylinder continuous.
SYM_ORDER = {'cube': 4, 'cylinder': None, 'triangular_prism': 3, 'star': 5,
             'moon': 1, 'square_ring': 4}
GRIPPER_ORDER = 2


def period_deg(obj_name):
    n = SYM_ORDER[obj_name]
    if n is None:
        return None
    return 360.0 / (n * GRIPPER_ORDER // gcd(n, GRIPPER_ORDER))


def target_and_ref(task_name, variation):
    """(grasped object name, reference grasp frame name), or None if no grasp metric."""
    if task_name == 'insert_onto_square_peg':
        return 'square_ring', 'waypoint1'
    if task_name == 'place_shape_in_shape_sorter':
        s = SORT_SHAPES[variation]
        return s, '%s_grasp_point' % s
    return None


def twist_tilt_deg(R_ref, R):
    """Twist of R relative to R_ref about R_ref's z axis, and the angle between z axes."""
    rel = R_ref.T @ R
    x, y, z, w = Rotation.from_matrix(rel).as_quat()
    twist = np.degrees(2 * np.arctan2(z, w))
    twist = (twist + 180.0) % 360.0 - 180.0
    tilt = np.degrees(np.arccos(np.clip(rel[2, 2], -1.0, 1.0)))
    return float(twist), float(tilt)


def wrap(angle, period):
    return float((angle + period / 2.0) % period - period / 2.0)


def scene_poses(task_env, decimals=5):
    """Poses (xyz + quat xyzw) of every shape in the task tree, for drift checks."""
    base = task_env._task.get_base()
    out = {}
    for o in base.get_objects_in_tree(object_type=ObjectType.SHAPE):
        out[o.get_name()] = [round(float(v), decimals) for v in o.get_pose()]
    return out


class GraspTracker:
    def __init__(self, env, task_name, variation):
        tr = target_and_ref(task_name, variation)
        assert tr is not None, task_name
        self.env = env
        self.obj_name, self.ref_name = tr
        self.obj = Object.get_object(self.obj_name)
        ref = Object.get_object(self.ref_name)
        self.period = period_deg(self.obj_name)
        self.T_obj_ref = np.linalg.inv(self.obj.get_matrix()) @ ref.get_matrix()
        self.events = []
        self._pre_obj = None
        self._start_obj = self.obj.get_matrix()

    def ref_matrix(self, obj_matrix=None):
        m = self.obj.get_matrix() if obj_matrix is None else obj_matrix
        return m @ self.T_obj_ref

    def before_step(self):
        self._pre_obj = self.obj.get_matrix()

    def after_step(self, step_id, prev_open, obs):
        """Record an event if the gripper went from open to closed during this step."""
        if not (prev_open > 0.5 and float(obs.gripper_open) < 0.5):
            return None
        tip = self.env._robot.arm.get_tip().get_matrix()
        obj_m = self.obj.get_matrix()
        ref = self.ref_matrix(obj_m)
        twist, tilt = twist_tilt_deg(ref[:3, :3], tip[:3, :3])
        grasped = [o.get_name() for o in self.env._robot.gripper.get_grasped_objects()]
        d = tip[:3, 3] - ref[:3, 3]
        ev = {
            "step": int(step_id),
            "grasped": grasped,
            "target_grasped": self.obj_name in grasped,
            "tilt_deg": tilt,
            "yaw_raw_deg": twist,
            "dist_xy_mm": float(np.linalg.norm(d[:2]) * 1000),
            "dz_mm": float(d[2] * 1000),
            "tip_pose": [round(float(v), 5) for v in obs.gripper_pose],
        }
        # object yaw change since episode start (pushed during approach / turned by the fingers)
        ev["obj_turn_since_start_deg"] = twist_tilt_deg(self._start_obj[:3, :3], obj_m[:3, :3])[0]
        ev["obj_shift_since_start_mm"] = float(np.linalg.norm(obj_m[:2, 3] - self._start_obj[:2, 3]) * 1000)
        if self._pre_obj is not None:
            # how much the object itself turned during this step (approach + closing)
            ev["obj_turn_deg"] = twist_tilt_deg(self._pre_obj[:3, :3], obj_m[:3, :3])[0]
            pre_twist, _ = twist_tilt_deg(self.ref_matrix(self._pre_obj)[:3, :3], tip[:3, :3])
            if self.period is not None:
                ev["yaw_err_pre_deg"] = wrap(pre_twist, self.period)
        if self.period is not None:
            err = wrap(twist, self.period)
            ev["yaw_err_deg"] = err
            ev["yaw_err_norm"] = abs(err) / (self.period / 2.0)  # 0 = aligned, 0.5 = chance mean
        self.events.append(ev)
        return ev

    def target_held_before(self):
        return any(e["target_grasped"] for e in self.events)

    def true_yaw_down(self):
        """Yaw of the live grasp frame vs a fixed top-down frame (Rx(180)), wrapped mod P: the
        quantity the yaw probe predicts (probe_yaw.py, theta)."""
        if self.period is None:
            return None
        down = Rotation.from_euler("x", 180, degrees=True).as_matrix()
        return wrap(twist_tilt_deg(down, self.ref_matrix()[:3, :3])[0], self.period)

    def _apply(self, act, R_ref, P, cur_quat):
        """R_new = R_pred Rz(-e). cur_quat None: e = twist mod P (nearest the prediction); else e takes the
        twist to the multiple of P nearest the current gripper's twist (same reference)."""
        q = np.asarray(act[3:7], dtype=np.float64)
        R_pred = Rotation.from_quat(q / np.linalg.norm(q)).as_matrix()
        tp = twist_tilt_deg(R_ref, R_pred)[0]
        if cur_quat is None:
            e = wrap(tp, P)
        else:
            qc = np.asarray(cur_quat, dtype=np.float64)
            tc = twist_tilt_deg(R_ref, Rotation.from_quat(qc / np.linalg.norm(qc)).as_matrix())[0]
            e = wrap(tp - P * round(tc / P), 360.0)
        R_new = R_pred @ Rotation.from_euler("z", -e, degrees=True).as_matrix()
        act[3:7] = Rotation.from_matrix(R_new).as_quat()
        return e

    def probe_fix(self, act, theta, cur_quat=None):
        """As oracle_fix, but the reference is the probe's estimate: R_ref = Rx(180) Rz(theta)."""
        if self.period is None or theta is None:
            return None
        R_ref = Rotation.from_euler("x", 180, degrees=True).as_matrix() @ \
            Rotation.from_euler("z", theta, degrees=True).as_matrix()
        return self._apply(act, R_ref, self.period, cur_quat)

    def oracle_fix(self, act, cur_quat=None):
        """Remove the symmetry-wrapped yaw error of keypose `act` (xyz, quat xyzw, grip)
        against the object's current grasp frame, in place: R_new = R_pred Rz(-e), so the
        twist about the reference z becomes a multiple of P while tilt and position are kept.
        Returns the removed error (deg), or None if the object's yaw is undefined."""
        if self.period is None:
            return None
        return self._apply(act, self.ref_matrix()[:3, :3], self.period, cur_quat)

    def summary(self):
        first_target = next((e for e in self.events if e["target_grasped"]), None)
        return {
            "object": self.obj_name, "ref_frame": self.ref_name,
            "period_deg": self.period, "n_close": len(self.events),
            "first_close": self.events[0] if self.events else None,
            "first_target_grasp": first_target,
            "events": self.events,
        }
