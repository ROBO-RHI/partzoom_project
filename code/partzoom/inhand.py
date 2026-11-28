"""In-hand pose helpers shared by demo_inhand_ref.py and comp_eval.py.

The objects' symmetry axis is vertical and the gripper points down during the carry, so symmetric
equivalents of an in-hand rotation R (object in the gripper-tip frame) are Rz(k * 360/n) @ R,
rotations about the gripper's own z axis.
"""
import numpy as np

FOLD = {'cube': 4, 'cylinder': 0, 'triangular_prism': 3, 'star': 5, 'moon': 1, 'square_ring': 4}


def rz(deg):
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def yaw_dev(R, R0, n):
    """Signed rotation (deg) about the gripper z axis taking R0 to R, modulo the n-fold symmetry.

    n = 0 means continuous symmetry (returns 0); n = 1 means no symmetry."""
    if n == 0:
        return 0.0
    M = R @ R0.T
    d = np.degrees(np.arctan2(M[1, 0], M[0, 0]))
    p = 360.0 / n
    return float((d + p / 2) % p - p / 2)


def corrected_inhand(H, ref, n):
    """The in-hand transform the policy implicitly assumes: H with its yaw about the gripper axis and
    its planar offset replaced by the expert's (nearest symmetric equivalent); height and tilt kept."""
    dy = yaw_dev(H[:3, :3], np.array(ref["R0"]), n)
    H0 = H.copy()
    H0[:3, :3] = rz(-dy) @ H[:3, :3]
    H0[0, 3], H0[1, 3] = ref["xyz"][0], ref["xyz"][1]
    return H0, dy
