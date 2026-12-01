"""Read & Compensate: release compensation for eval_rollouts.py (--release_comp 1|2, --release_log 1).

Only the RELEASE keypose (the first predicted keypose that opens the gripper while it is closed and > 5 cm
above the height where it closed; no simulator state used for this test) is corrected for the in-hand yaw e (object yaw vs the
demo's nominal grip, mod the object's own symmetry P: ring/cube 90, prism 120, star 72, moon 360):
  1. turn the pose by -e about the tip's vertical axis (a grasp turned by delta about the grasp point holds
     the object turned by -delta about that point, so this restores the nominal object pose);
  2. of the symmetric equivalents (turn by k*P about the object centre, which is where the symmetry acts;
     the prism's grasp point is 8 mm off centre), keep the one whose gripper yaw is nearest the current one.
e comes from the in-hand probe (mode 1: CLIP-coarse tokens within the probe's radius of the tip, one ridge
head per object, rc_probe.py) or from the simulator (mode 2, oracle). Cylinder: no compensation.
Why only the release: the policy predicts the release from the observation after transport and follows the
gripper's current yaw; correcting the transport keypose too made it apply the correction twice (test, prism).
Logged per episode: e (probe and true) per step, the applied turn, and at the first release while holding
the target, the object's yaw and xy error vs the expert object pose there (the expert tip at release, i.e.
the sort drop point / insert waypoint4, holding the object in the nominal grip of canon_relabel.T_GO).
"""
import numpy as np
import torch
from pyrep.objects.dummy import Dummy

from partzoom.canon_relabel import T_GO, obj_origin_xy, rot_about, to_vec, wrap, yaw
from partzoom.diag2_expert import M

VIS = {"square_ring": 90.0, "cube": 90.0, "triangular_prism": 120.0, "star": 72.0, "moon": 360.0}
LIFT_M = 0.05


def twist_z(Ra, Rb):
    R = Rb @ Ra.T
    return float(np.degrees(np.arctan2(R[1, 0] - R[0, 1], R[0, 0] + R[1, 1])))


class Compensator:
    def __init__(self, env, tracker, task, mode, params):
        self.env, self.tracker, self.mode, self.params = env, tracker, mode, params
        self.obj = tracker.obj_name
        self.P = VIS.get(self.obj)
        self.exp_tip_name = "waypoint4" if task.startswith("insert") else f"{self.obj}_drop_point"
        self.grasp_z, self.active, self.e = None, False, None
        self.steps, self.turns, self.release, self.searches = [], [], None, []

    def _true_inhand(self):
        if self.P is None:
            return None
        tip = self.env._robot.arm.get_tip().get_matrix(); To = self.tracker.obj.get_matrix()
        return wrap(wrap(yaw(To) - yaw(tip)) + T_GO[self.obj][1], self.P)

    def _held(self):
        return self.obj in [o.get_name() for o in self.env._robot.gripper.get_grasped_objects()]

    @torch.no_grad()
    def _probe(self, model, rgb, pcd, instr, gripper_pose):
        from partzoom.probe_yaw import coarse_tokens, radius_pool
        k = f"inhand:{self.obj}"
        if f"{k}/mean" not in self.params:
            return None
        toks, tpos = coarse_tokens(model, rgb.cuda(), pcd.cuda(), instr)
        c = torch.as_tensor(np.asarray(gripper_pose[:3], np.float64)).float().cuda()
        mu, _ = radius_pool(toks, tpos, c, float(self.params["radius"]))
        x = (mu.float().cpu().numpy().astype(np.float64) - self.params[f"{k}/mean"]) / self.params[f"{k}/scale"]
        y = self.params[f"{k}/coef"] @ x + self.params[f"{k}/intercept"]
        return wrap(float(np.degrees(np.arctan2(y[0], y[1]))) * self.P / 360.0, self.P)

    def observe(self, step_id, obs, model, rgb, pcd, instr):
        """called once per policy step, on the observation the step's prediction was made from"""
        closed = float(obs.gripper_open) < 0.5
        if not closed:
            self.grasp_z = None
        elif self.grasp_z is None:
            self.grasp_z = float(obs.gripper_pose[2])
        self.active = bool(closed and self.grasp_z is not None and obs.gripper_pose[2] > self.grasp_z + LIFT_M)
        self.e = None
        rec = {"step": step_id, "closed": closed, "active": self.active}
        if closed and self._held():
            rec["e_true"] = self._true_inhand()
        if self.active and self.P is not None:
            if self.mode == 1:
                self.e = self._probe(model, rgb, pcd, instr, obs.gripper_pose)
            elif self.mode == 2:
                self.e = rec.get("e_true")
            rec["e_used"] = self.e
            if self.mode == 1 and self.e is not None and rec.get("e_true") is not None:
                rec["probe_err"] = wrap(self.e - rec["e_true"], self.P)
        self.steps.append(rec)

    def before_act(self, step_id, act, obs, prev_open):
        """called before each executed keypose; corrects it in place, logs the first release"""
        releasing = prev_open < 0.5 and act[7] > 0.5
        if self.mode and self.active and self.e is not None and releasing:
            T = M(act[:7])
            T1 = rot_about(T, T[:2, 3], -self.e)
            xy = obj_origin_xy(T1, self.obj)
            cur = yaw(M(obs.gripper_pose))
            n = int(round(360.0 / self.P))
            T2 = min((rot_about(T1, xy, k * self.P) for k in range(n)), key=lambda Tk: abs(wrap(yaw(Tk) - cur)))
            v = to_vec(T2, act[3:7], act[7])
            self.turns.append({"step": step_id, "e": self.e, "turn_deg": wrap(yaw(T2) - yaw(T)),
                               "shift_mm": float(np.linalg.norm(T2[:2, 3] - T[:2, 3]) * 1000),
                               "pred_yaw": yaw(T), "cur_yaw": cur, "final_yaw": yaw(T2)})
            act[:7] = v[:7]
        if self.release is None and releasing and self.P is not None and self._held():
            tip = self.env._robot.arm.get_tip().get_matrix(); To = self.tracker.obj.get_matrix()
            T_in = np.linalg.inv(tip) @ To
            T_obj = M(act[:7]) @ T_in                     # object where this keypose puts it
            T_xt = Dummy(self.exp_tip_name).get_matrix()  # expert tip at release; expert object = nominal grip
            self.release = {"step": step_id, "inhand_true": self._true_inhand(),
                            "yaw_err_deg": wrap(yaw(T_obj) - (yaw(T_xt) - T_GO[self.obj][1]), self.P),
                            "xy_err_mm": float(np.linalg.norm(T_obj[:2, 3] - obj_origin_xy(T_xt, self.obj)) * 1000),
                            "compensated": bool(self.turns and self.turns[-1]["step"] == step_id),
                            "exec_yaw": yaw(M(act[:7])), "expert_tip_yaw": yaw(T_xt)}

    def summary(self):
        return {"mode": self.mode, "object": self.obj, "period": self.P, "steps": self.steps,
                "turns": self.turns, "release": self.release, "searches": self.searches}


# ---------------------------------------------------------------- contact search (variant e)
SEARCH_STEP_M = 0.002      # descent step while looking for contact
SEARCH_LAG_M = 0.0015      # tip this far above the commanded height = blocked (contact)
PRESS_M = 0.004            # light press: command this far below the contact height
FOUND_M = 0.003            # tip this far below the contact height after pressing = the shape went in


def spiral(n=8, r0=0.002, r1=0.006):
    """n offsets, radius r0 -> r1, golden-angle spaced (xy, m)"""
    out = []
    for k in range(n):
        r = r0 + (r1 - r0) * k / max(n - 1, 1); th = np.radians(137.5 * k)
        out.append((r * np.cos(th), r * np.sin(th)))
    return out


def contact_search(env, task, obj, act, n=8, sim_obj=None):
    """Before opening at the release keypose `act` (gripper still closed): lower to contact (proprioceptive:
    the arm stops short of the commanded height), then press lightly at the predicted xy and at n spiral offsets
    (2-6 mm). 'Found' = the tip sinks > 3 mm below the contact height under a light press (the shape entered
    the slot); also if the first contact is > 5 mm below the predicted release height (it went in on the way
    down). Stops at the first find; otherwise returns to the predicted xy resting at contact. Edits act[:3] to
    the final position (where the gripper then opens). Simulator state is only logged, never used."""
    tip = env._robot.arm.get_tip()
    base = np.asarray(act, float).copy(); base[7] = 0.0
    x0, y0, zr = (float(v) for v in base[:3])
    oz = (lambda: float(sim_obj.get_position()[2])) if sim_obj is not None else (lambda: float("nan"))
    log = {"found": False, "where": None, "moves": 0, "error": None}

    def go(x, y, z):
        a = base.copy(); a[0], a[1], a[2] = x, y, z
        task.step(np.r_[a, 1.0]); log["moves"] += 1
        return np.asarray(tip.get_position(), float)

    try:
        z, zc, p = zr + 0.030, None, None
        for _ in range(26):                                  # descend from 30 mm above to 20 mm below
            p = go(x0, y0, z)
            if p[2] > z + SEARCH_LAG_M:
                zc = float(p[2]); break
            z -= SEARCH_STEP_M
        if zc is None:
            zc = float(p[2])
        log.update(contact_rel_pred_mm=(zc - zr) * 1000, obj_z_contact=oz())
        xy = (x0, y0)
        if zc < zr - 0.005:
            log.update(found=True, where="descent")
        else:
            for k, (dx, dy) in enumerate([(0.0, 0.0)] + spiral(n)):
                x, y = x0 + dx, y0 + dy
                go(x, y, zc + 0.002)                         # lift 2 mm, shift
                p = go(x, y, zc - PRESS_M)                   # press lightly
                if p[2] < zc - FOUND_M:
                    xy = (x, y); log.update(found=True, where=k, offset_mm=[dx * 1000, dy * 1000]); break
            if not log["found"]:
                p = go(x0, y0, zc + 0.001)                   # back to the predicted xy, resting at contact
        act[0], act[1], act[2] = xy[0], xy[1], float(p[2])
    except Exception as ex:                                  # planner failure: open where we are
        log["error"] = f"{type(ex).__name__}: {ex}"[:150]
        q = np.asarray(tip.get_position(), float); act[0], act[1], act[2] = q
    log.update(obj_z_end=oz(), final_rel_pred_mm=[(float(act[0]) - x0) * 1000, (float(act[1]) - y0) * 1000,
                                                    (float(act[2]) - zr) * 1000])
    return log
