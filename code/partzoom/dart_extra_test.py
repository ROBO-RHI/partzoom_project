"""Self-test of dart_extra (extra DART frames appended per sample): shapes, labels, histories; validation untouched."""
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from partzoom.dart_selftest import make  # noqa
import partzoom.dart_selftest as T  # noqa

T.DART_DIR = sys.argv[1] if len(sys.argv) > 1 else "data/partzoom/dart8"
K = 3
ds = make(0.0); ds._dart_extra = K
dv = make(0.0, training=False); dv._dart_extra = K
n_ext = 0
for e in range(0, ds._num_episodes, 7):
    task, var, file = ds._episodes[e]
    s = ds[e]
    T_ = len(s["frame_id"])
    for k in ("rgbs", "pcds", "action", "instr", "curr_gripper", "curr_gripper_history", "trajectory", "regions"):
        assert s[k].shape[0] == T_, (k, s[k].shape, T_)
    side = Path(T.DART_DIR) / f"{task}+{var}" / Path(file).name
    if side.exists():
        n_ext += 1
        ex = s["frame_id"][-K:]
        assert (ex == 1).all()
        for j in range(T_ - K, T_):
            assert torch.allclose(s["trajectory"][j, 0].float(), s["curr_gripper"][j].float(), atol=1e-4)
            assert torch.allclose(s["trajectory"][j, -1].float(), s["action"][j].float(), atol=1e-4), "traj end != label"
            assert torch.allclose(s["curr_gripper_history"][j, 2], s["curr_gripper"][j])
    v = dv[e]
    assert len(v["frame_id"]) <= 5, "validation got extra frames"
print(f"samples with extra frames: {n_ext}; DART EXTRA SELFTEST OK")
