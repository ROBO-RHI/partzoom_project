"""Compare offline val evaluations (partzoom/offline_eval.py outputs): position,
rotation and predicted-grasp yaw error, per model and task, plus paired changes.

usage (from code/):
  python partzoom/val_grasp_yaw.py --runs zoom=A.json zoom_xattn=B.json \
      --pairs zoom_xattn:zoom --out OUT.md [--flag_pct 20]

Rows are matched across runs on (task, episode, seed, keyframe), so pairs compare
predictions on identical inputs. Grasp yaw is defined at grasp keyframes (gripper
open, demo action closes it) against the demo grasp, modulo object symmetry
(cylinder excluded). Aligned = |err| <= P/8.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

TASKS = ["insert_onto_square_peg", "place_shape_in_shape_sorter", "slide_block_to_color_target"]
SHORT = {"insert_onto_square_peg": "insert peg", "place_shape_in_shape_sorter": "sort shape",
         "slide_block_to_color_target": "slide block"}


def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float("nan"), float("nan")
    m = x[np.random.RandomState(seed).randint(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def key(r):
    return (r["task"], r["episode"], r["seed"], r["kf"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="name=path.json")
    p.add_argument("--pairs", nargs="*", default=[], help="new:ref")
    p.add_argument("--out", required=True)
    p.add_argument("--flag_pct", type=float, default=None,
                   help="mark paired mean increases above this %% (decision rule)")
    p.add_argument("--title", default="Offline val comparison")
    a = p.parse_args()
    runs = {}
    for s in a.runs:
        n, f = s.split("=", 1)
        runs[n] = {key(r): r for r in json.load(open(f))["rows"]}
    tasks = [t for t in TASKS if any(k[0] == t for R in runs.values() for k in R)]
    L = [f"# {a.title}\n",
         "Position and rotation errors over all val keyframes; grasp yaw over grasp keyframes "
         "(predicted vs demo grasp, modulo symmetry; cylinder excluded). Aligned = |err| ≤ P/8. "
         "Normalised = |err|/(P/2), 0.5 for a random yaw.\n",
         "## Per model\n",
         "| model | task | keyframes | pos mean / median (cm) | rot mean / median (°) | grasps (yaw-defined) | grasp yaw mean / median abs (°) | aligned | normalised [95% CI] |",
         "|---|---|---|---|---|---|---|---|---|"]
    J = {"per_model": {}, "pairs": {}, "flags": []}
    for n, R in runs.items():
        for t in tasks:
            rows = [r for k, r in R.items() if k[0] == t]
            if not rows:
                continue
            pos = np.array([r["pos_cm"] for r in rows])
            rot = np.array([r["rot_deg"] for r in rows])
            g = [r for r in rows if r.get("grasp_yaw_err_deg") is not None]
            ge = np.abs([r["grasp_yaw_err_deg"] for r in g])
            nm = [abs(r["grasp_yaw_err_deg"]) / (r["grasp_period"] / 2) for r in g]
            al = sum(abs(r["grasp_yaw_err_deg"]) <= r["grasp_period"] / 8 for r in g)
            lo, hi = boot_ci(nm)
            J["per_model"][f"{n}/{t}"] = {"n": len(rows), "pos_mean": pos.mean(), "rot_mean": rot.mean(),
                                          "grasp_n": len(g), "grasp_yaw_mean": float(ge.mean()) if len(g) else None,
                                          "aligned": al, "norm_mean": float(np.mean(nm)) if nm else None}
            gcell = (f"{ge.mean():.1f} / {np.median(ge):.1f} | {al}/{len(g)} ({100*al/len(g):.0f}%) | "
                     f"{np.mean(nm):.3f} [{lo:.3f}, {hi:.3f}]") if len(g) else "– | – | –"
            L.append(f"| `{n}` | {SHORT[t]} | {len(rows)} | {pos.mean():.2f} / {np.median(pos):.2f} | "
                     f"{rot.mean():.2f} / {np.median(rot):.2f} | {len(g)} | {gcell} |")
    if a.pairs:
        L += ["", "## Paired changes (new vs ref, identical inputs)\n",
              "Δ% = (mean_new − mean_ref) / mean_ref. Wilcoxon signed-rank on per-prediction errors."
              + (f" ⚠ marks a mean increase above {a.flag_pct:.0f}% (decision rule)." if a.flag_pct else "") + "\n",
              "| new vs ref | task | metric | n | ref mean | new mean | Δ% mean | ref median | new median | Δ% median | Wilcoxon p |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for pr in a.pairs:
            new, ref = pr.split(":")
            for t in tasks:
                ks = [k for k in runs[ref] if k[0] == t and k in runs[new]]
                for metric, get in [("position (cm)", lambda r: r["pos_cm"]),
                                    ("rotation (°)", lambda r: r["rot_deg"]),
                                    ("grasp yaw abs (°)", lambda r: None if r.get("grasp_yaw_err_deg") is None else abs(r["grasp_yaw_err_deg"]))]:
                    pairs = [(get(runs[ref][k]), get(runs[new][k])) for k in ks]
                    pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
                    if not pairs:
                        continue
                    x, y = np.array(pairs).T
                    dm = 100 * (y.mean() - x.mean()) / x.mean()
                    dmed = 100 * (np.median(y) - np.median(x)) / np.median(x)
                    pw = stats.wilcoxon(y, x).pvalue if np.any(y != x) else 1.0
                    flag = a.flag_pct is not None and dm > a.flag_pct
                    if flag:
                        J["flags"].append(f"{new} vs {ref} / {t} / {metric}: {dm:+.0f}%")
                    J["pairs"][f"{new}:{ref}/{t}/{metric}"] = {"n": len(x), "ref": x.mean(), "new": y.mean(), "dpct_mean": dm,
                                                              "dpct_median": dmed, "p": pw}
                    L.append(f"| `{new}` vs `{ref}` | {SHORT[t]} | {metric} | {len(x)} | {x.mean():.2f} | {y.mean():.2f} | "
                             f"{dm:+.1f}%{' ⚠' if flag else ''} | {np.median(x):.2f} | {np.median(y):.2f} | {dmed:+.1f}% | {pw:.3f} |")
        if a.flag_pct is not None:
            L.append("")
            L.append(("**Decision rule triggered:** " + "; ".join(J["flags"])) if J["flags"]
                     else f"**Decision rule not triggered:** no paired mean increase above {a.flag_pct:.0f}%.")
    Path(a.out).write_text("\n".join(L) + "\n")
    Path(a.out).with_suffix(".json").write_text(json.dumps(J, indent=1, default=float))
    print("\n".join(L))


if __name__ == "__main__":
    main()
