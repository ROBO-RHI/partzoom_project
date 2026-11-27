"""Probe-guided approach, robustness variants (round 6b follow-up, insert peg).

The round-6b probe pools the policy's kf-0 CLIP-coarse tokens inside the padded *oracle* object box.
This script refits that linear probe (same features, same ridge / sin-cos target / symmetry as
probe_yaw.py export, train only) with poolings that need less or no oracle information:
  box        tokens in the padded object box (round 6b; must reproduce probe_yaw.py's val error)
  all        every coarse token of every camera
  radius_R   tokens within R m of the policy's OWN predicted approach position (the first keypose
             predicted from kf 0 with the closed-loop history [kf0]*3), R in RADII; the radius used in
             closed loop is chosen on val error (never on test rollouts)
and measures, offline, the box probe's val error when the box is shifted by Gaussian noise
(sigma 1 / 2 cm per axis, NOISE_DRAWS draws per episode).

usage (from code/):
  python partzoom/probe_variants.py extract --checkpoint <ckpt> --out eval_logs/partzoom/r6/probe_var/<name>.npz
  python partzoom/probe_variants.py fit --features eval_logs/partzoom/r6/probe_var/<name>.npz \
      --export_dir eval_logs/partzoom/r6/probe_var/<name> --report ../results/r6_probe_variants_<name>.md
"""
import argparse
import glob
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from partzoom.grasp_metrics import period_deg, target_and_ref, wrap  # noqa

TASK = "insert_onto_square_peg"
RADII = (0.03, 0.05, 0.08, 0.12)
SIGMAS = (0.01, 0.02)
NOISE_DRAWS = 10


@torch.no_grad()
def extract(a):
    import blosc
    from scipy.spatial.transform import Rotation
    import partzoom.probe_yaw as py
    from partzoom.eval_rollouts import build_model
    from utils.common_utils import get_gripper_loc_bounds
    py.REF_DOWN = Rotation.from_euler("x", 180, degrees=True).as_matrix()
    torch.backends.cudnn.benchmark = False
    bounds = get_gripper_loc_bounds("tasks/18_peract_tasks_location_bounds.json", buffer=0.04, task=None)
    ns = argparse.Namespace(checkpoint=a.checkpoint, token_mode="fps", zoom=0, zoom_tokens=256,
                            rel_cap=0.5, crop_size=128, crop_margin=0.25)
    m = build_model(ns, bounds)
    instructions = pickle.load(open("instructions/peract/instructions.pkl", "rb"))
    F, meta = {}, []
    for split in ("train", "val"):
        for f in sorted(glob.glob(f"data/partzoom/packaged/{split}/{TASK}+*/ep*.dat")):
            var = int(f.split("+")[-1].split("/")[0])
            P = period_deg(target_and_ref(TASK, var)[0])
            ep = pickle.loads(blosc.decompress(open(f, "rb").read()))
            grip = torch.stack([g[0] for g in ep[4]])
            gt = torch.stack([x[0] for x in ep[2]]).numpy()
            kg = np.where((grip[:, 7].numpy() > 0.5) & (gt[:, 7] < 0.5))[0]
            if len(kg) == 0:
                continue
            theta = py.grasp_yaw(gt[int(kg[0]), 3:7], P)
            st = torch.as_tensor(ep[1])
            rgb = (st[0:1, :, 0] / 2 + 0.5).cuda()
            pcd = st[0:1, :, 1].cuda()
            i0 = list(instructions[TASK][var])[0][None].cuda()  # as in probe_yaw.py / eval_rollouts.py
            toks, tpos = py.coarse_tokens(m, rgb, pcd, i0)
            box = torch.as_tensor(np.array(ep[7][0])[0]).float().cuda()
            box = torch.stack([box[0] - py.PAD, box[1] + py.PAD])
            rec = {"box": py.pool(toks, tpos, box, box.mean(0))[0], "all": toks.mean(0)}
            # the policy's own approach prediction from kf 0 (closed-loop history: replicate padding)
            epi = int(Path(f).stem[2:])
            torch.manual_seed(100003 * 0 + epi)
            hist = torch.stack([grip[0]] * 3)[None, :, :7].float().cuda()
            pred = m(torch.zeros(1, 1, 8).cuda(), torch.zeros(1, 1, dtype=torch.bool).cuda(), rgb, pcd, i0,
                     hist, run_inference=True, regions=None)[0, -1].cpu().numpy()
            c = torch.as_tensor(pred[:3]).float().cuda()
            ns_ = {}
            for r in RADII:
                rec[f"radius_{r:.2f}"], ns_[r] = py.radius_pool(toks, tpos, c, r)
            if split == "val":
                rs = np.random.RandomState(epi)
                for s in SIGMAS:
                    for k in range(NOISE_DRAWS):
                        b = box + torch.as_tensor(rs.normal(0, s, 3)).float().cuda()
                        rec[f"boxnoise_{s:.2f}_{k}"] = py.pool(toks, tpos, b, b.mean(0))[0]
            for k, v in rec.items():
                F.setdefault(k, []).append(v.float().cpu().numpy())
            meta.append({"split": split, "file": f, "episode": epi, "variation": var, "theta": float(theta),
                         "period": P, "pred_approach": pred[:3].tolist(),
                         "demo_approach": gt[0, :3].tolist(), "box_centre": box.mean(0).tolist(),
                         "n_radius": {str(r): n for r, n in ns_.items()}})
            print(split, Path(f).parent.name, Path(f).stem, f"theta {theta:+.1f}",
                  f"approach err {np.linalg.norm(pred[:3] - gt[0, :3]) * 100:.1f} cm", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **{k: np.stack(v) for k, v in F.items()})
    Path(a.out).with_suffix(".meta.json").write_text(json.dumps(meta))


def fit(a):
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    from partzoom.probe_yaw import boot, decode_err, target
    D = np.load(a.features)
    meta = json.loads(Path(a.features).with_suffix(".meta.json").read_text())
    split = np.array([m["split"] for m in meta])
    theta = np.array([m["theta"] for m in meta]); P = np.array([m["period"] for m in meta])
    tr, te = split == "train", split == "val"
    ep_te = np.array([m["episode"] for m in meta])[te]
    J, rows = {}, []

    def stats(e):
        e = np.abs(e)
        lo, hi = boot(e, np.mean)
        return {"mean": float(e.mean()), "ci": [float(lo), float(hi)], "median": float(np.median(e)),
                "aligned": float(np.mean(e <= P[te][0] / 8))}

    probes = {}
    for mode in ["box", "all"] + [f"radius_{r:.2f}" for r in RADII]:
        X = D[mode]
        sc = StandardScaler().fit(X[tr])
        r = RidgeCV(alphas=np.logspace(-2, 6, 17)).fit(sc.transform(X[tr]), target(theta[tr], P[tr]))
        e = decode_err(r.predict(sc.transform(X[te])), theta[te], P[te])
        probes[mode] = (sc, r)
        J[mode] = dict(stats(e), alpha=float(r.alpha_), n_train=int(tr.sum()), n_val=int(te.sum()))
        rows.append((mode, J[mode]))
    # box probe (fit on clean boxes) applied to noisy boxes, val
    sc, r = probes["box"]
    for s in SIGMAS:
        es = [decode_err(r.predict(sc.transform(D[f"boxnoise_{s:.2f}_{k}"])), theta[te], P[te])
              for k in range(NOISE_DRAWS)]
        e = np.mean(np.abs(es), 0)  # per episode, averaged over draws
        J[f"box+noise{s:.2f}"] = dict(stats(e), note="clean-box probe, shifted boxes, mean over draws")
        rows.append((f"box, shifted σ = {s * 100:.0f} cm", J[f"box+noise{s:.2f}"]))
    best = min((f"radius_{r:.2f}" for r in RADII), key=lambda k: J[k]["mean"])
    J["chosen_radius"] = float(best.split("_")[1])
    pa = np.array([m["pred_approach"] for m in meta]); da = np.array([m["demo_approach"] for m in meta])
    bc = np.array([m["box_centre"] for m in meta])
    J["pred_approach_err_cm"] = float(np.median(np.linalg.norm(pa - da, axis=1)) * 100)
    J["pred_approach_to_box_centre_cm"] = float(np.median(np.linalg.norm(pa - bc, axis=1)) * 100)
    nr = {str(r): float(np.median([m["n_radius"][str(r)] for m in meta])) for r in RADII}
    # exports for eval_rollouts.py --oracle_grasp_yaw 3
    out_dir = Path(a.export_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for mode, pool_name, extra in (("box", "box", {}), ("all", "all", {}),
                                   (best, "radius", {"radius": np.array(J["chosen_radius"])})):
        sc, r = probes[mode]
        e = J[mode]["mean"]
        np.savez(out_dir / f"probe_{pool_name}.npz", **{
            f"{TASK}/mean": sc.mean_, f"{TASK}/scale": sc.scale_, f"{TASK}/coef": r.coef_,
            f"{TASK}/intercept": r.intercept_, f"{TASK}/alpha": np.array(r.alpha_),
            f"{TASK}/val_mean_abs_err": np.array(e), "pool": np.array(pool_name), **extra})
    L = [f"# Probe variants (insert peg, kf 0, `{Path(a.features).stem}`)\n",
         "Generated by `code/partzoom/probe_variants.py`. Linear (ridge) probe on the policy's CLIP-coarse "
         "tokens of the first observation, fit on train episodes, scored on val episodes (yaw error modulo "
         f"90°, 95% bootstrap CI over episodes). The radius for closed loop is the one with the lowest val error "
         f"(**{J['chosen_radius'] * 100:.0f} cm**). The policy's predicted approach position is a median "
         f"{J['pred_approach_err_cm']:.1f} cm from the demo's approach and {J['pred_approach_to_box_centre_cm']:.1f} cm "
         "from the object-box centre.\n",
         "| pooling | val mean abs error (°) [95% CI] | median (°) | aligned ≤ 11.25° | tokens pooled (median) |",
         "|---|---|---|---|---|"]
    for name, s in rows:
        n = nr.get(name.split("_")[1], "") if name.startswith("radius") else ""
        L.append(f"| {name} | {s['mean']:.2f} [{s['ci'][0]:.2f}, {s['ci'][1]:.2f}] | {s['median']:.2f} | "
                 f"{s['aligned'] * 100:.0f}% | {n} |")
    Path(a.report).write_text("\n".join(L) + "\n")
    Path(a.report).with_suffix(".json").write_text(json.dumps(J, indent=1))
    print("\n".join(L))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["extract", "fit"])
    p.add_argument("--checkpoint")
    p.add_argument("--out")
    p.add_argument("--features")
    p.add_argument("--export_dir")
    p.add_argument("--report")
    a = p.parse_args()
    extract(a) if a.stage == "extract" else fit(a)


if __name__ == "__main__":
    main()
