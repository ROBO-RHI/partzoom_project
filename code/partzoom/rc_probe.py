"""Read & Compensate: linear probes on a policy's CLIP-coarse tokens (steps 2, 3 and 6).

Stages (from code/):
  inhand-extract --checkpoint C --out F.npz
      features of the in-hand probe observations (inhand_collect.py): mean of the coarse tokens within
      --radius (12 cm) of the gripper tip. Labels: true in-hand yaw (sim) mod the object's visual period.
  inhand-fit --features F.npz --out_dir D
      ridge -> [sin, cos](2 pi theta / P), one probe per object (periods differ: ring/cube 90, prism 120,
      star 72, moon 360), fit on train (held grasps, both phases), scored on val. Exports D/inhand_probe.npz.
  kf0-extract --checkpoint C --out F.npz
      kf-0 (first observation) features of the packaged train/val insert/sort demos: mean of the coarse tokens
      in the padded object box (as R6b.4's probe) and within 12 cm of the box centre. Label: demo grasp yaw
      mod the GRASP period (object + gripper 180: ring/cube 90, prism 60, star 36, moon 180).
  kf0-fit --features F.npz --out_dir D
      pooled (one probe per task, as R6b.4) vs per-shape probes; box vs radius pooling; val error per shape.
      Exports D/approach_probe.npz (box pooling; per-shape heads for sort if they beat pooled on val).
"""
import argparse
import glob
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import blosc
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from partzoom.grasp_metrics import period_deg, target_and_ref, wrap  # noqa

VIS = {"square_ring": 90.0, "cube": 90.0, "triangular_prism": 120.0, "star": 72.0, "moon": 360.0}
TASKS = ["insert_onto_square_peg", "place_shape_in_shape_sorter"]
OBJS = ["square_ring", "cube", "triangular_prism", "star", "moon"]


def load_model(ckpt):
    from partzoom.eval_rollouts import build_model
    from utils.common_utils import get_gripper_loc_bounds
    bounds = get_gripper_loc_bounds("tasks/18_peract_tasks_location_bounds.json", buffer=0.04, task=None)
    ns = argparse.Namespace(checkpoint=ckpt, token_mode="fps", zoom=0, zoom_tokens=256, rel_cap=0.5,
                            crop_size=128, crop_margin=0.25, zoom_phase=0, zoom_xattn=0)
    return build_model(ns, bounds)


def target(theta, P):
    a = 2 * np.pi * np.asarray(theta) / np.asarray(P)
    return np.stack([np.sin(a), np.cos(a)], 1)


def decode(pred, P):
    return np.array([wrap(x, p) for x, p in zip(np.degrees(np.arctan2(pred[:, 0], pred[:, 1])) * np.asarray(P) / 360.0, P)])


def fit(X, theta, P):
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X)
    r = RidgeCV(alphas=np.logspace(-2, 6, 17)).fit(sc.transform(X), target(theta, P))
    return sc, r


def predict(sc, r, X, P):
    return decode(r.predict(sc.transform(X)), P)


def export_keys(prefix, sc, r, P, err):
    return {f"{prefix}/mean": sc.mean_, f"{prefix}/scale": sc.scale_, f"{prefix}/coef": r.coef_,
            f"{prefix}/intercept": r.intercept_, f"{prefix}/alpha": np.array(r.alpha_),
            f"{prefix}/period": np.array(P), f"{prefix}/val_mean_abs_err": np.array(err)}


def stats(e):
    e = np.abs(np.asarray(e, float))
    return {"n": int(len(e)), "mean": float(e.mean()) if len(e) else None,
            "median": float(np.median(e)) if len(e) else None}


# ---------------------------------------------------------------- in-hand
@torch.no_grad()
def inhand_extract(a):
    from partzoom.eval_rollouts import obs_inputs
    from partzoom.generate_demos import CAMERAS
    from partzoom.probe_yaw import coarse_tokens, radius_pool
    model = load_model(a.checkpoint)
    instructions = pickle.load(open("instructions/peract/instructions.pkl", "rb"))
    X, meta = [], []
    for split in ["train", "val"]:
        for f in sorted(Path(a.inhand_dir, split).glob("*.blosc")):
            rec = pickle.loads(blosc.decompress(f.read_bytes()))
            if rec.get("skip"):
                continue
            for o in rec["obs"]:
                ob = SimpleNamespace(gripper_pose=o["gripper_pose"], gripper_open=o["gripper_open"],
                                     **{f"{c}_rgb": o["rgb"][i] for i, c in enumerate(CAMERAS)},
                                     **{f"{c}_point_cloud": o["pcd"][i] for i, c in enumerate(CAMERAS)})
                rgb, pcd, _ = obs_inputs(ob)
                instr = list(instructions[rec["task"]][rec["variation"]])[0][None].cuda()
                toks, tpos = coarse_tokens(model, rgb.cuda(), pcd.cuda(), instr)
                c = torch.as_tensor(np.asarray(o["gripper_pose"][:3], np.float64)).float().cuda()
                mu, n = radius_pool(toks, tpos, c, a.radius)
                X.append(mu.float().cpu().numpy())
                meta.append({"split": split, "task": rec["task"], "episode": rec["episode"], "object": rec["object"],
                             "tag": rec.get("tag", ""), "offset_range": rec.get("offset_range", 25.0),
                             "delta": rec["delta"], "phase": o["phase"], "held": bool(o["held"]),
                             "lifted_mm": o["lifted_mm"], "theta": o["inhand_deg"], "n_tokens": n})
            print(f.name, len(meta), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, X=np.stack(X))
    Path(a.out).with_suffix(".meta.json").write_text(json.dumps(meta))
    print("saved", a.out, len(meta))


def inhand_fit(a):
    X = np.load(a.features)["X"]
    meta = json.loads(Path(a.features).with_suffix(".meta.json").read_text())
    ok = np.array([m["held"] and m["lifted_mm"] > 30 for m in meta])
    split = np.array([m["split"] for m in meta]); obj = np.array([m["object"] for m in meta])
    theta = np.array([m["theta"] for m in meta]); phase = np.array([m["phase"] for m in meta])
    delta = np.array([abs(m["delta"]) for m in meta])
    J = {"radius_m": a.radius, "n_total": len(meta), "n_held_lifted": int(ok.sum()), "objects": {}}
    out = {}
    for o in OBJS:
        P = VIS[o]
        tr = ok & (obj == o) & (split == "train"); te = ok & (obj == o) & (split == "val")
        if tr.sum() < 5 or te.sum() == 0:
            continue
        sc, r = fit(X[tr], theta[tr], np.full(tr.sum(), P))
        e = np.array([wrap(p - t, P) for p, t in zip(predict(sc, r, X[te], np.full(te.sum(), P)), theta[te])])
        # reference: always predicting the nominal grip (0)
        e0 = np.array([wrap(-t, P) for t in theta[te]])
        d = {"period": P, "n_train": int(tr.sum()), "n_val": int(te.sum()), "alpha": float(r.alpha_),
             "all": stats(e), "predict_zero": stats(e0),
             "label_sd_val": float(np.std(theta[te])),
             "by_phase": {ph: stats(e[phase[te] == ph]) for ph in ["transport", "pre_release"]}}
        if o == "triangular_prism":
            d["by_offset"] = {"|offset| <= 25": stats(e[delta[te] <= 25]), "|offset| > 25": stats(e[delta[te] > 25])}
        J["objects"][o] = d
        out.update(export_keys(f"inhand:{o}", sc, r, P, float(np.abs(e).mean())))
        print(o, json.dumps(d))
    out["radius"] = np.array(a.radius)
    # grasp outcomes of the scripted grasps, per object and offset size (wide prism pass included)
    G = {}
    for o in OBJS:
        for lo, hi in [(0, 25), (25, 45), (45, 61)]:
            s = [m for m in meta if m["object"] == o and lo <= abs(m["delta"]) < hi and m["phase"] == "transport"]
            if s:
                G[f"{o} |offset| {lo}-{hi}"] = {"n": len(s), "held_lifted": sum(m["held"] and m["lifted_mm"] > 30 for m in s)}
    J["grasp_outcomes"] = G
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    np.savez(Path(a.out_dir, "inhand_probe.npz"), **out)
    Path(a.out_dir, "inhand_probe.json").write_text(json.dumps(J, indent=1))


# ---------------------------------------------------------------- kf0 approach
@torch.no_grad()
def kf0_extract(a):
    from scipy.spatial.transform import Rotation
    import partzoom.probe_yaw as py
    from partzoom.probe_yaw import PAD, coarse_tokens, grasp_yaw, pool, radius_pool
    py.REF_DOWN = Rotation.from_euler("x", 180, degrees=True).as_matrix()   # as probe_yaw.main()
    model = load_model(a.checkpoint)
    instructions = pickle.load(open("instructions/peract/instructions.pkl", "rb"))
    Xb, Xr, meta = [], [], []
    for split in ("train", "val"):
        for task in TASKS:
            for f in sorted(glob.glob(f"{a.data}/{split}/{task}+*/ep*.dat")):
                var = int(f.split("+")[-1].split("/")[0])
                obj = target_and_ref(task, var)[0]
                P = period_deg(obj)
                if P is None:
                    continue
                ep = pickle.loads(blosc.decompress(open(f, "rb").read()))
                grip = torch.stack([g[0] for g in ep[4]])
                gt = torch.stack([x[0] for x in ep[2]]).numpy()
                kg = np.where((grip[:, 7].numpy() > 0.5) & (gt[:, 7] < 0.5))[0]
                if len(kg) == 0:
                    continue
                theta = grasp_yaw(gt[int(kg[0]), 3:7], P)
                st = torch.as_tensor(ep[1])
                rgb = (st[0:1, :, 0] / 2 + 0.5).cuda(); pcd = st[0:1, :, 1].cuda()
                box = torch.as_tensor(np.array(ep[7][0])[0]).float().cuda()
                box = torch.stack([box[0] - PAD, box[1] + PAD])
                instr = list(instructions[task][var])[0][None].cuda()
                toks, tpos = coarse_tokens(model, rgb, pcd, instr)
                mu, _, n, _ = pool(toks, tpos, box, box.mean(0))
                mr, nr = radius_pool(toks, tpos, box.mean(0), a.radius)
                Xb.append(mu.float().cpu().numpy()); Xr.append(mr.float().cpu().numpy())
                meta.append({"split": split, "task": task, "variation": var, "episode": int(Path(f).stem[2:]),
                             "object": obj, "period": P, "theta": theta, "n_box": n, "n_radius": nr})
            print(split, task, len(meta), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, box=np.stack(Xb), radius=np.stack(Xr))
    Path(a.out).with_suffix(".meta.json").write_text(json.dumps(meta))
    print("saved", a.out, len(meta))


def kf0_fit(a):
    D = np.load(a.features)
    meta = json.loads(Path(a.features).with_suffix(".meta.json").read_text())
    split = np.array([m["split"] for m in meta]); task = np.array([m["task"] for m in meta])
    obj = np.array([m["object"] for m in meta]); theta = np.array([m["theta"] for m in meta])
    P = np.array([m["period"] for m in meta])
    J = {"radius_m": a.radius}
    heads = {}
    for pool_name in ["box", "radius"]:
        X = D[pool_name]
        for t in TASKS:
            tr, te = (task == t) & (split == "train"), (task == t) & (split == "val")
            # pooled: one probe for the task (all shapes, each label at its own period), as R6b.4
            sc, r = fit(X[tr], theta[tr], P[tr])
            e_pool = np.array([wrap(p - th, q) for p, th, q in zip(predict(sc, r, X[te], P[te]), theta[te], P[te])])
            heads[(pool_name, t, "pooled")] = (sc, r)
            # per shape: one probe per object
            e_shape = np.full(te.sum(), np.nan)
            idx_te = np.where(te)[0]
            for o in sorted(set(obj[tr])):
                tro, teo = tr & (obj == o), te & (obj == o)
                if tro.sum() < 5 or teo.sum() == 0:
                    continue
                so, ro = fit(X[tro], theta[tro], P[tro])
                heads[(pool_name, t, o)] = (so, ro)
                pr = predict(so, ro, X[teo], P[teo])
                for j, (p, th, q) in zip(np.where(teo)[0], zip(pr, theta[teo], P[teo])):
                    e_shape[np.searchsorted(idx_te, j)] = wrap(p - th, q)
            for o in sorted(set(obj[te])):
                m = obj[te] == o
                J.setdefault(pool_name, {}).setdefault(t, {})[o] = {
                    "period": float(P[te][m][0]), "pooled": stats(e_pool[m]), "per_shape": stats(e_shape[m])}
            J[pool_name][t]["all"] = {"pooled": stats(e_pool), "per_shape": stats(e_shape)}
            print(pool_name, t, json.dumps(J[pool_name][t]["all"]))
    # export: box pooling (the closed-loop setting of R6b.4); sort per-shape heads if they beat pooled on val
    out, choice = {}, {}
    for t in TASKS:
        a_ = J["box"][t]["all"]
        use_shape = t == TASKS[1] and a_["per_shape"]["mean"] < a_["pooled"]["mean"]
        choice[t] = "per_shape" if use_shape else "pooled"
        sc, r = heads[("box", t, "pooled")]
        out.update(export_keys(t, sc, r, 0.0, a_["pooled"]["mean"]))
        if use_shape:
            for o in OBJS:
                if ("box", t, o) in heads:
                    so, ro = heads[("box", t, o)]
                    out.update(export_keys(f"{t}:{o}", so, ro, period_deg(o), J["box"][t][o]["per_shape"]["mean"]))
    J["export_choice"] = choice
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    np.savez(Path(a.out_dir, "approach_probe.npz"), pool=np.array("box"), **out)
    Path(a.out_dir, "approach_probe.json").write_text(json.dumps(J, indent=1))
    print("export", choice)


def kf0_refit(a):
    """Refit the cube and prism approach heads on the packaged train demos + new scenes (rc_newscenes.py), hold out
    the last --holdout new scenes per shape as extra val. Compare with the current per-shape heads (--base_probe) on
    the packaged val and on the held-out new scenes. Export --base_probe with the cube/prism heads replaced."""
    t = TASKS[1]
    D = np.load(a.features); meta = json.loads(Path(a.features).with_suffix(".meta.json").read_text())
    base = dict(np.load(a.base_probe))
    NX, NM = [], []
    for f in a.newscenes:
        NX.append(np.load(f)["box"]); NM += json.loads(Path(f).with_suffix(".meta.json").read_text())
    NX = np.concatenate(NX)
    J = {"holdout_per_shape": a.holdout, "objects": {}}
    out = dict(base)

    def head(prefix, X, P):
        x = (X - base[f"{prefix}/mean"]) / base[f"{prefix}/scale"]
        y = x @ base[f"{prefix}/coef"].T + base[f"{prefix}/intercept"]
        return decode(y, np.full(len(X), P))

    for o in ["cube", "triangular_prism"]:
        P = period_deg(o)
        old = [i for i, m in enumerate(meta) if m["task"] == t and m["object"] == o]
        otr = [i for i in old if meta[i]["split"] == "train"]; ova = [i for i in old if meta[i]["split"] == "val"]
        new = sorted([i for i, m in enumerate(NM) if m["object"] == o], key=lambda i: NM[i]["seed"])
        ntr, nva = new[:-a.holdout], new[-a.holdout:]
        th_o = np.array([m["theta"] for m in meta]); th_n = np.array([m["theta"] for m in NM])
        Xtr = np.concatenate([D["box"][otr], NX[ntr]]); ytr = np.concatenate([th_o[otr], th_n[ntr]])
        sc, r = fit(Xtr, ytr, np.full(len(ytr), P))
        err = lambda pr, th: np.array([wrap(p_ - q, P) for p_, q in zip(pr, th)])  # noqa
        res = {}
        for name, X, th in [("packaged val", D["box"][ova], th_o[ova]), ("new held-out", NX[nva], th_n[nva])]:
            res[name] = {"current": stats(err(head(f"{t}:{o}", X, P), th)),
                         "refit": stats(err(predict(sc, r, X, np.full(len(X), P)), th))}
        # data-size control: refit on the packaged train demos only, same code (should match the current head)
        sc0, r0 = fit(D["box"][otr], th_o[otr], np.full(len(otr), P))
        res["new held-out"]["refit, packaged train only"] = stats(err(predict(sc0, r0, NX[nva], np.full(len(nva), P)), th_n[nva]))
        J["objects"][o] = {"period": P, "n_train_packaged": len(otr), "n_train_new": len(ntr), "n_val_packaged": len(ova),
                           "n_val_new": len(nva), "alpha": float(r.alpha_), **res}
        out.update(export_keys(f"{t}:{o}", sc, r, P, res["new held-out"]["refit"]["mean"]))
        print(o, json.dumps(J["objects"][o]))
    pr = J["objects"]["triangular_prism"]["new held-out"]
    J["gate"] = {"rule": "prism refit mean |err| on the new held-out scenes < 8 deg and below the current head",
                 "prism_refit_mean": pr["refit"]["mean"], "prism_current_mean": pr["current"]["mean"]}
    J["gate"]["pass"] = bool(pr["refit"]["mean"] < 8.0 and pr["refit"]["mean"] < pr["current"]["mean"])
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    np.savez(Path(a.out_dir, "approach_probe.npz"), **out)
    Path(a.out_dir, "approach_refit.json").write_text(json.dumps(J, indent=1))
    print("GATE", "YES" if J["gate"]["pass"] else "NO")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["inhand-extract", "inhand-fit", "kf0-extract", "kf0-fit", "kf0-refit"])
    p.add_argument("--newscenes", nargs="+", default=[])
    p.add_argument("--base_probe", default="eval_logs/partzoom/read_comp/probes/baseline_lr1e5/approach_probe.npz")
    p.add_argument("--holdout", type=int, default=50)
    p.add_argument("--checkpoint")
    p.add_argument("--out")
    p.add_argument("--features")
    p.add_argument("--out_dir")
    p.add_argument("--inhand_dir", default="eval_logs/partzoom/read_comp/inhand")
    p.add_argument("--data", default="data/partzoom/packaged")
    p.add_argument("--radius", type=float, default=0.12)
    a = p.parse_args()
    {"inhand-extract": inhand_extract, "inhand-fit": inhand_fit,
     "kf0-extract": kf0_extract, "kf0-fit": kf0_fit, "kf0-refit": kf0_refit}[a.stage](a)


if __name__ == "__main__":
    main()
