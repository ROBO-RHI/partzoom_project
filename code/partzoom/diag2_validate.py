"""Check diag2_expert keyposes against the val demos' recorded keypose actions (packaged field 2)."""
import json, pickle, sys
from pathlib import Path
import blosc, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from partzoom.diag2_expert import M, P, scene_frames, expert_pose, pos_err, yaw_err, tilt_err, OPEN
G = json.load(open(sys.argv[1])); root = Path(sys.argv[2])
for task, eps in G.items():
    rows = []
    for ep, rec in eps.items():
        f = root / f"{task}+{rec['variation']}" / f"ep{ep}.dat"
        if not f.exists():
            print("missing", f); continue
        D = pickle.loads(blosc.decompress(f.read_bytes()))
        acts = [np.asarray(x).reshape(-1)[:8] for x in D[2]]
        obj, fr = scene_frames(task, rec); To = M(rec["shapes"][obj])
        ex = [P(expert_pose(fr, i, To)) for i in range(5)]
        for k, a in enumerate(acts):
            best = min(range(5), key=lambda i: pos_err(a, ex[i]))
            rows.append((k, best, pos_err(a, ex[k]) * 1000 if k < 5 else np.nan,
                         abs(yaw_err(a[3:7], ex[min(k, 4)][3:7])), tilt_err(a[3:7], ex[min(k, 4)][3:7]), a[7], len(acts)))
    r = np.array(rows, float)
    print(task, "episodes", len(eps), "keyframe counts", sorted(set(r[:, 6].astype(int))))
    for k in sorted(set(r[:, 0].astype(int))):
        s = r[r[:, 0] == k]
        print(f"  action k{k}: nearest wp == k in {np.mean(s[:,1]==k)*100:.0f}%  pos err mm median {np.median(s[:,2]):.1f} max {np.max(s[:,2]):.1f}"
              f"  |yaw| median {np.median(s[:,3]):.2f} max {np.max(s[:,3]):.2f}  tilt max {np.max(s[:,4]):.2f}  open mean {s[:,5].mean():.2f} (expert {OPEN[k] if k<5 else '-'})")
