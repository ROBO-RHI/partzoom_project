"""Self-test of the DART frame-1 swap in RegionRLBenchDataset (run before training dart_lr1e5).

Checks, on real training episodes: with dart_p = 1, every sample containing frame 1 of an episode that has
alternatives gets an alternative's current pose (curr_gripper, history, trajectory start) while the label
(action) and trajectory end stay the demo's true grasp; with dart_p = 0.5 about half are swapped; and
validation / dart_p = 0 is untouched.
"""
import pickle
import random
import sys
from pathlib import Path

import blosc
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from partzoom.main_partzoom import RegionRLBenchDataset  # noqa
from utils.common_utils import load_instructions  # noqa

TASKS = ["insert_onto_square_peg", "place_shape_in_shape_sorter"]


DART_DIR = sys.argv[2] if len(sys.argv) > 2 else "data/partzoom/dart"


def make(p, training=True):
    instr = load_instructions("instructions/peract/instructions.pkl", tasks=TASKS, variations=tuple(range(200)))
    taskvar = [(t, v) for t, vi in instr.items() for v in vi.keys()]
    return RegionRLBenchDataset(root="data/partzoom/packaged/train", instructions=instr, taskvar=taskvar,
                                max_episode_length=5, max_episodes_per_task=-1,
                                cameras=("left_shoulder", "right_shoulder", "wrist", "front"),
                                image_rescale=(0.75, 1.25), return_low_lvl_trajectory=True,
                                dense_interpolation=True, interpolation_length=2, cache_size=0,
                                training=training, num_iters=100, region_source="part", bounds=None,
                                dart_dir=DART_DIR, dart_p=p)


def check(ds, n_eps=60):
    swapped = total = 0
    random.seed(0)
    for e in random.sample(range(ds._num_episodes), n_eps):
        task, var, file = ds._episodes[e]
        side = Path(DART_DIR) / f"{task}+{var}" / Path(file).name
        if not side.exists():
            continue
        alts = pickle.loads(blosc.decompress(open(side, "rb").read()))["alts"]
        ep = pickle.loads(blosc.decompress(open(file, "rb").read()))
        s = ds[e]
        fid = s["frame_id"].tolist()
        if 1 not in fid:
            continue
        j = fid.index(1)
        total += 1
        cur = s["curr_gripper"][j]
        is_alt = any(torch.allclose(cur, a["grip"][0], atol=1e-5) for a in alts)
        is_orig = torch.allclose(cur, ep[4][1][0], atol=1e-5)
        assert is_alt != is_orig, "frame 1 pose is neither the demo's nor an alternative's"
        alt_now = next((a for a in alts if torch.allclose(cur, a["grip"][0], atol=1e-5)), None)
        lab = alt_now["label"][0] if alt_now is not None and "label" in alt_now else ep[2][1][0]
        end = lab if alt_now is not None and "label" in alt_now else ep[5][1][-1]
        assert torch.allclose(s["action"][j], lab, atol=1e-5), "label wrong"
        assert torch.allclose(s["trajectory"][j, -1].float(), end.float(), atol=1e-4), "trajectory end wrong"
        assert torch.allclose(s["trajectory"][j, 0].float(), cur.float(), atol=1e-4), "trajectory start != current pose"
        assert torch.allclose(s["curr_gripper_history"][j, 2], cur), "history not updated"
        if 2 in fid:
            assert torch.allclose(s["curr_gripper_history"][fid.index(2), 1], cur), "next frame's history not updated"
        if is_alt and "label" not in alt_now:
            a = next(a for a in alts if torch.allclose(cur, a["grip"][0], atol=1e-5))
            yaw = np.degrees(np.arctan2(*_yaw(ep[4][1][0], cur)))
            assert abs(abs(yaw) - abs(a["delta"])) < 1.5, f"alt yaw {yaw:.1f} vs delta {a['delta']:.1f}"
        swapped += is_alt
    return swapped, total


def _yaw(q0, q1):
    from scipy.spatial.transform import Rotation as Rot
    M = Rot.from_quat(q0[3:7].numpy()).as_matrix().T @ Rot.from_quat(q1[3:7].numpy()).as_matrix()
    return M[1, 0], M[0, 0]


if __name__ == "__main__":
    n_alt = len(list(Path(DART_DIR).glob("*/*.dat")))
    print(f"episodes with alternatives: {n_alt}")
    assert n_alt >= int(sys.argv[1]) if len(sys.argv) > 1 else n_alt > 100
    s1, t1 = check(make(1.0)); print(f"dart_p=1.0: swapped {s1}/{t1}"); assert t1 > 0 and s1 == t1
    s5, t5 = check(make(0.5)); print(f"dart_p=0.5: swapped {s5}/{t5}"); assert 0.2 < s5 / t5 < 0.8
    s0, t0 = check(make(1.0, training=False)); print(f"validation mode: swapped {s0}/{t0}"); assert s0 == 0
    print("DART SELFTEST OK")
