"""Offline readout comparison for the sort approach yaw (cube, prism), on `baseline_lr1e5`'s kf-0 coarse tokens.

Data: rc_tokens.py (packaged train/val demos + 300 new scenes per shape). Per shape:
  train = packaged train demos + the first 250 new scenes (by seed); val = the last 50 new scenes (primary) and
  the packaged val demos (5-6; secondary). Target [sin, cos](2 pi theta / P), P = grasp period (cube 90, prism 60).
Readouts:
  ridge      StandardScaler + RidgeCV on the box-pooled mean (the current probe; refit as in rc_probe.py kf0-refit)
  mlp1/mlp2  1 / 2 hidden layers (GELU, dropout 0.1) on the same standardized box mean
  attn       attention pooling: learned queries (multi-head) attend over the coarse tokens within 12 cm of the box
             centre (keys/values from [token, Fourier(rel. position)]), then linear
  ridge learning curve: 25% / 50% / 100% of the training scenes (20 random subsets each)
Hyperparameters of mlp/attn are chosen by 5-fold CV on train only; the chosen config is trained with 5 seeds on all of
train. A scene's error for a seeded method is the mean |error| over the 5 seeds; CIs bootstrap over val scenes;
paired differences vs ridge bootstrap the per-scene difference (+ Wilcoxon signed-rank).
usage (from code/): python partzoom/rc_readout.py
"""
import argparse
import itertools
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from partzoom.grasp_metrics import wrap  # noqa
from partzoom.rc_probe import fit as ridge_fit, predict as ridge_predict  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"
NAME = {"cube": "cube", "triangular_prism": "prism"}
SEEDS = 5


def tgt(theta, P):
    a = 2 * np.pi * np.asarray(theta) / P
    return np.stack([np.sin(a), np.cos(a)], 1)


def err(pred, theta, P):
    th = np.degrees(np.arctan2(pred[:, 0], pred[:, 1])) * P / 360.0
    return np.array([abs(wrap(a - b, P)) for a, b in zip(th, theta)])


def boot_ci(e, n=10000, seed=0):
    rng = np.random.default_rng(seed); e = np.asarray(e)
    m = e[rng.integers(0, len(e), (n, len(e)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


# ---------------------------------------------------------------- models
class MLP(nn.Module):
    def __init__(self, d, h, layers):
        super().__init__()
        mods, k = [], d
        for _ in range(layers):
            mods += [nn.Linear(k, h), nn.GELU(), nn.Dropout(0.1)]; k = h
        self.net = nn.Sequential(*mods, nn.Linear(k, 2))

    def forward(self, x):
        return self.net(x)


def fourier(rel, nf=4):
    f = 2 ** torch.arange(nf, device=rel.device).float() * np.pi / 0.12    # wavelengths from 24 cm down to 3 cm
    x = rel[..., None] * f
    return torch.cat([x.sin(), x.cos()], -1).flatten(-2)                     # (..., 3 * 2 * nf)


class AttnPool(nn.Module):
    def __init__(self, d_tok, d, heads):
        super().__init__()
        din = d_tok + 24
        self.k, self.v = nn.Linear(din, d), nn.Linear(din, d)
        self.q = nn.Parameter(torch.randn(heads, d // heads) * 0.1)
        self.heads, self.dh = heads, d // heads
        self.drop = nn.Dropout(0.1)
        self.out = nn.Linear(d, 2)

    def forward(self, tok, rel, mask):
        x = torch.cat([tok, fourier(rel)], -1)                               # (B, N, din)
        B, N, _ = x.shape
        k = self.k(x).view(B, N, self.heads, self.dh); v = self.v(x).view(B, N, self.heads, self.dh)
        w = torch.einsum("bnhd,hd->bnh", k, self.q) / np.sqrt(self.dh)
        w = w.masked_fill(~mask[..., None], -1e9).softmax(1)
        pooled = torch.einsum("bnh,bnhd->bhd", w, v).reshape(B, -1)
        return self.out(self.drop(pooled))


def train_torch(make, data_tr, y_tr, data_te, wd, seed, epochs, bs, lr=1e-3):
    torch.manual_seed(seed); np.random.seed(seed)
    m = make().to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    y = torch.as_tensor(y_tr, dtype=torch.float32, device=DEV)
    n = len(y)
    for _ in range(epochs):
        m.train()
        for idx in torch.randperm(n, device=DEV).split(bs):
            loss = ((m(*[d[idx] for d in data_tr]) - y[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        return m(*data_te).cpu().numpy()


def pad_tokens(items, mu, sd):
    n = max(len(x["tokens"]) for x in items)
    tok = np.zeros((len(items), n, items[0]["tokens"].shape[1]), np.float32)
    rel = np.zeros((len(items), n, 3), np.float32); mask = np.zeros((len(items), n), bool)
    for i, x in enumerate(items):
        k = len(x["tokens"])
        tok[i, :k] = (x["tokens"].astype(np.float32) - mu) / sd; rel[i, :k] = x["rel"]; mask[i, :k] = True
    return [torch.as_tensor(tok, device=DEV), torch.as_tensor(rel, device=DEV), torch.as_tensor(mask, device=DEV)]


def run_shape(items, P, log):
    new = sorted([x for x in items if x["source"] == "new"], key=lambda x: x["id"])
    tr = [x for x in items if x["source"] == "packaged_train"] + new[:-50]
    vals = {"new held-out": new[-50:], "packaged val": [x for x in items if x["source"] == "packaged_val"]}
    th_tr = np.array([x["theta"] for x in tr]); y_tr = tgt(th_tr, P)
    Xb = lambda S: np.stack([x["box"] for x in S]).astype(np.float64)  # noqa
    res = {}   # method -> val set -> per-scene errors

    # ridge
    sc, r = ridge_fit(Xb(tr), th_tr, np.full(len(tr), P))
    res["ridge"] = {k: err(r.predict(sc.transform(Xb(V))), [x["theta"] for x in V], P) for k, V in vals.items()}
    log(f"  ridge alpha={r.alpha_:g}: " + ", ".join(f"{k} {v.mean():.2f}" for k, v in res["ridge"].items()))

    # learning curve (ridge)
    rng = np.random.default_rng(0); lc = {}
    for frac in (0.25, 0.5, 1.0):
        draws = 1 if frac == 1.0 else 20
        per = {k: [] for k in vals}
        for _ in range(draws):
            idx = np.arange(len(tr)) if frac == 1.0 else rng.choice(len(tr), int(round(frac * len(tr))), replace=False)
            s_, r_ = ridge_fit(Xb(tr)[idx], th_tr[idx], np.full(len(idx), P))
            for k, V in vals.items():
                per[k].append(err(r_.predict(s_.transform(Xb(V))), [x["theta"] for x in V], P))
        lc[frac] = {"n_train": int(round(frac * len(tr))), "draws": draws,
                    **{k: {"mean": float(np.mean([e.mean() for e in v])),
                           "draw_range": [float(np.percentile([e.mean() for e in v], 2.5)),
                                          float(np.percentile([e.mean() for e in v], 97.5))],
                           "per_scene": np.mean(v, 0)} for k, v in per.items()}}
        log(f"  ridge {int(frac * 100)}% (n={lc[frac]['n_train']}): new held-out {lc[frac]['new held-out']['mean']:.2f}")

    # MLPs on the standardized box mean
    mu, sd = Xb(tr).mean(0), Xb(tr).std(0) + 1e-6
    T = lambda S: [torch.as_tensor((Xb(S) - mu) / sd, dtype=torch.float32, device=DEV)]  # noqa
    folds = np.array_split(np.random.default_rng(1).permutation(len(tr)), 5)

    def cv(make, data_fn, wd, epochs, bs):
        e = []
        for f in folds:
            trn = np.setdiff1d(np.arange(len(tr)), f)
            A = [tr[i] for i in trn]; B = [tr[i] for i in f]
            pr = train_torch(make, data_fn(A), tgt(th_tr[trn], P), data_fn(B), wd, 0, epochs, bs)
            e.append(err(pr, th_tr[f], P))
        return float(np.concatenate(e).mean())

    cfg = {}
    for layers in (1, 2):
        grid = list(itertools.product((32, 128), (1e-3, 1e-2, 1e-1)))
        scores = {(h, wd): cv(lambda h=h: MLP(120, h, layers), T, wd, 400, 32) for h, wd in grid}
        best = min(scores, key=scores.get); cfg[f"mlp{layers}"] = {"hidden": best[0], "wd": best[1], "cv": scores[best]}
        E = {k: [] for k in vals}
        for s in range(SEEDS):
            for k, V in vals.items():
                pr = train_torch(lambda: MLP(120, best[0], layers), T(tr), y_tr, T(V), best[1], s, 400, 32)
                E[k].append(err(pr, [x["theta"] for x in V], P))
        res[f"mlp{layers}"] = {k: np.mean(v, 0) for k, v in E.items()}
        cfg[f"mlp{layers}"]["seed_means"] = {k: [float(e.mean()) for e in v] for k, v in E.items()}
        log(f"  mlp{layers} {cfg[f'mlp{layers}']}: new held-out {res[f'mlp{layers}']['new held-out'].mean():.2f}")

    # attention pooling over the tokens within 12 cm
    allt = np.concatenate([x["tokens"].astype(np.float32) for x in tr]); tmu, tsd = allt.mean(0), allt.std(0) + 1e-6
    D = lambda S: pad_tokens(S, tmu, tsd)  # noqa
    grid = list(itertools.product((32, 64), (1, 4), (1e-2, 1e-1)))
    scores = {(d, h, wd): cv(lambda d=d, h=h: AttnPool(120, d, h), D, wd, 150, 32) for d, h, wd in grid}
    best = min(scores, key=scores.get); cfg["attn"] = {"d": best[0], "heads": best[1], "wd": best[2], "cv": scores[best]}
    E = {k: [] for k in vals}
    for s in range(SEEDS):
        for k, V in vals.items():
            pr = train_torch(lambda: AttnPool(120, best[0], best[1]), D(tr), y_tr, D(V), best[2], s, 150, 32)
            E[k].append(err(pr, [x["theta"] for x in V], P))
    res["attn"] = {k: np.mean(v, 0) for k, v in E.items()}
    cfg["attn"]["seed_means"] = {k: [float(e.mean()) for e in v] for k, v in E.items()}
    log(f"  attn {cfg['attn']}: new held-out {res['attn']['new held-out'].mean():.2f}")
    return {"n_train": len(tr), "n_val": {k: len(v) for k, v in vals.items()}, "res": res, "lc": lc, "cfg": cfg,
            "n_tokens_median": float(np.median([len(x["tokens"]) for x in tr]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default="eval_logs/partzoom/read_comp/feat/tokens_baseline_lr1e5.pkl")
    ap.add_argument("--out", default="../results/read_compensate/readout_offline")
    a = ap.parse_args()
    X = pickle.load(open(a.tokens, "rb"))
    R = {}
    for o, P in (("triangular_prism", 60.0), ("cube", 90.0)):
        print(o, flush=True)
        R[o] = run_shape([x for x in X if x["object"] == o], P, lambda s: print(s, flush=True))
    L = []; A = L.append
    A("# Offline readouts for the sort approach yaw (cube, prism)\n")
    A("Generated by `code/partzoom/rc_readout.py`; offline only, the method is unchanged. `baseline_lr1e5` kf-0 "
      "coarse tokens (`rc_tokens.py`). Per shape: train = packaged train demos + 250 new scenes; val = 50 held-out new "
      "scenes (primary) and the packaged val demos (5–6, too few for firm conclusions). Error = |yaw error| mod the "
      "grasp period (cube 90°, prism 60°). CIs: bootstrap over val scenes (95%). Seeded models: per-scene error averaged "
      "over 5 training seeds. Hyperparameters by 5-fold CV on train only.\n")
    A("Note: the new prism scenes were regenerated from their seeds for this token set; 45 of 300 came out different "
      "from the first generation (the reset depends on the simulator's history: prism ran after cube in one process "
      "here). Features and labels within this set come from the same scene, and every readout below uses it, so the "
      "comparison is consistent; the ridge numbers differ slightly from `approach_refit.md` for that reason.\n")
    for o, d in R.items():
        A(f"## {NAME[o]} (train n = {d['n_train']}; val {d['n_val']['new held-out']} new + {d['n_val']['packaged val']} packaged; "
          f"median {d['n_tokens_median']:.0f} tokens within 12 cm)\n")
        A("| readout | new held-out: mean [95% CI] | median | Δ vs ridge [95% CI], Wilcoxon p | packaged val: mean [95% CI] | config (CV on train) |")
        A("|---|---|---|---|---|---|")
        base = d["res"]["ridge"]["new held-out"]
        labels = {"ridge": "ridge (current probe, all train)", "mlp1": "MLP, 1 hidden layer", "mlp2": "MLP, 2 hidden layers",
                  "attn": "attention pooling (12 cm) + linear"}
        for k in ["ridge", "mlp1", "mlp2", "attn"]:
            e = d["res"][k]["new held-out"]; ep = d["res"][k]["packaged val"]
            if k == "ridge":
                dcol = "–"
            else:
                diff = e - base; ci = boot_ci(diff)
                dcol = f"{diff.mean():+.2f}° [{ci[0]:+.2f}, {ci[1]:+.2f}], p = {wilcoxon(e, base).pvalue:.3f}"
            c = d["cfg"].get(k, {})
            cs = "RidgeCV α" if k == "ridge" else ", ".join(f"{q} {v}" for q, v in c.items() if q not in ("cv", "seed_means"))
            sm = c.get("seed_means", {}).get("new held-out")
            seeds = f"; seed means {min(sm):.1f}–{max(sm):.1f}°" if sm else ""
            ci = boot_ci(e); cip = boot_ci(ep)
            A(f"| {labels[k]} | {e.mean():.2f}° [{ci[0]:.2f}, {ci[1]:.2f}]{seeds} | {np.median(e):.2f}° | {dcol} | "
              f"{ep.mean():.2f}° [{cip[0]:.2f}, {cip[1]:.2f}] | {cs} |")
        A("\n**Ridge learning curve** (random subsets of the training scenes, 20 draws; *range* = 2.5–97.5 percentile of "
          "the draws' mean error; CI = bootstrap over val scenes of the draw-averaged per-scene error):\n")
        A("| training scenes | new held-out: mean | range over draws | 95% CI | packaged val: mean |")
        A("|---|---|---|---|---|")
        for frac, v in d["lc"].items():
            nv = v["new held-out"]; ci = boot_ci(nv["per_scene"])
            rng_ = "–" if v["draws"] == 1 else f"{nv['draw_range'][0]:.2f}–{nv['draw_range'][1]:.2f}°"
            A(f"| {int(frac * 100)}% (n = {v['n_train']}) | {nv['mean']:.2f}° | {rng_} | "
              f"[{ci[0]:.2f}, {ci[1]:.2f}] | {v['packaged val']['mean']:.2f}° |")
        A("")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".md").write_text("\n".join(L) + "\n")
    J = {o: {"n_train": d["n_train"], "cfg": d["cfg"],
             "res": {k: {s: [float(x) for x in e] for s, e in v.items()} for k, v in d["res"].items()},
             "lc": {str(f): {k: (v if not isinstance(v, dict) else {q: (w.tolist() if isinstance(w, np.ndarray) else w)
                                                                     for q, w in v.items()}) for k, v in lc.items()}
                    for f, lc in d["lc"].items()}} for o, d in R.items()}
    Path(a.out + ".json").write_text(json.dumps(J, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
