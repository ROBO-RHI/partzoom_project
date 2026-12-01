"""Presentation figures -> results/figs_presentation/ (PNG, 300 dpi).

  fig1_main_results.png      control / Read & Compensate / oracle, insert and sort (success %, Wilson 95% CI,
                             exact McNemar p vs the same-session control; sort pooled over the replication sessions)
  fig2_copy_slope.png        baseline_lr1e5: predicted grasp-yaw error vs perturbed hover-yaw error (insert, val)
  fig3_angle_readout.png     linear-probe yaw error at kf 0 (CLIP coarse / CLIP zoom / SAM2) vs the policy's approach
  fig4_insert_robustness.png probe-guided approach on insert with degraded localization, control as a line
Colours: one accent (#257de0, the reference palette's categorical slot 1) for our method, greys for baselines; the
oracle ceiling is light grey with a hatch, so identity never rests on colour alone.
usage (from code/): python partzoom/make_presentation_figs.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

OUT = Path("../results/figs_presentation")
ACCENT, BASE, CEIL, INK, INK2, GRID = "#257de0", "#8c8c8c", "#cfcfcf", "#1f1f1f", "#5c5c5c", "#e6e6e6"
RC = "eval_logs/partzoom/read_comp"
plt.rcParams.update({"font.size": 16, "axes.titlesize": 19, "axes.labelsize": 17, "xtick.labelsize": 15,
                     "ytick.labelsize": 15, "legend.fontsize": 14, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.family": "DejaVu Sans",
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "figure.facecolor": "white", "axes.facecolor": "white"})


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def mcnemar(a, b):
    x = sum(1 for u, v in zip(a, b) if u and not v); y = sum(1 for u, v in zip(a, b) if v and not u)
    return x, y, (binomtest(x, x + y).pvalue if x + y else 1.0)


def load(path):
    return {r["episode"]: bool(r["success"]) for r in map(json.loads, open(path))} if Path(path).exists() else None


def pfmt(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}"


def bracket(ax, x0, x1, y, text, h=2.0):
    ax.plot([x0, x0, x1, x1], [y, y + h, y + h, y], color=INK2, lw=1.4, clip_on=False)
    ax.text((x0 + x1) / 2, y + h + 0.8, text, ha="center", va="bottom", fontsize=13.5, color=INK)


# ---------------------------------------------------------------- fig 1
def fig_main():
    T_I, T_S = "insert_onto_square_peg", "place_shape_in_shape_sorter"
    panels = []
    # insert: session 1 (control, (b), (c) in one session)
    c, m, o = (load(f"{RC}/{r}/{T_I}.jsonl") for r in ("control", "probe_comp", "oracle_comp"))
    eps = sorted(c)
    panels.append(("Insert peg", "100 test scenes, one session",
                   [c[e] for e in eps], [m[e] for e in eps], [o[e] for e in eps], [c[e] for e in eps]))
    # sort: (f) and its control pooled over the sessions run (4, and 5 if done); oracle with its own session-1 control
    sess = [s for s in ("session4", "session5") if load(f"{RC}/{s}/refit_search/{T_S}.jsonl") and
            load(f"{RC}/{s}/control/{T_S}.jsonl") and len(load(f"{RC}/{s}/refit_search/{T_S}.jsonl")) == 100]
    cs, ms = [], []
    for s in sess:
        C, M = load(f"{RC}/{s}/control/{T_S}.jsonl"), load(f"{RC}/{s}/refit_search/{T_S}.jsonl")
        cs += [C[e] for e in sorted(C)]; ms += [M[e] for e in sorted(C)]
    oc, oo = load(f"{RC}/control/{T_S}.jsonl"), load(f"{RC}/oracle_comp/{T_S}.jsonl")
    panels.append(("Sort shape", f"control, R&C: {len(sess)} sessions × 100 scenes; oracle: 1 session" if len(sess) > 1
                   else "100 test scenes",
                   cs, ms, [oo[e] for e in sorted(oc)], [oc[e] for e in sorted(oc)]))
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.6), sharey=True)
    J = {}
    for ax, (title, sub, ctrl, ours, orac, orac_ctrl) in zip(axes, panels):
        vals = [ctrl, ours, orac]
        names = ["Control\n(policy alone)", "Read &\nCompensate", "Oracle\n(ceiling)"]
        cols = [BASE, ACCENT, CEIL]
        for i, (v, col) in enumerate(zip(vals, cols)):
            k, n = sum(v), len(v); pct = 100 * k / n; lo, hi = wilson(k, n)
            ax.bar(i, pct, width=0.62, color=col, edgecolor="white", linewidth=2,
                   hatch="//" if i == 2 else None, zorder=2)
            ax.errorbar(i, pct, yerr=[[pct - lo], [hi - pct]], color=INK, capsize=7, lw=1.8, zorder=3)
            ax.text(i, 3, f"{pct:.0f}%", ha="center", va="bottom", fontsize=17, fontweight="bold",
                    color="white" if i < 2 else INK, zorder=4)
        _, _, p1 = mcnemar(ours, ctrl); _, _, p2 = mcnemar(orac, orac_ctrl)
        top = max(wilson(sum(v), len(v))[1] for v in vals)
        lab1 = pfmt(p1)
        if title == "Sort shape" and len(sess) > 1:
            psl = json.load(open("../results/read_compensate/replication.json"))["all"]["scene_level"]["p"]
            lab1 += f"\nscene-level {pfmt(psl)}"
        bracket(ax, 0, 1, top + 3, lab1)
        bracket(ax, 0, 2, top + (17 if "\n" in lab1 else 13), pfmt(p2) + ("" if orac_ctrl is ctrl else " (vs its own control)"))
        ax.set_xticks(range(3)); ax.set_xticklabels([f"{nm}\n({sum(v)}/{len(v)})" for nm, v in zip(names, vals)])
        ax.set_title(f"{title}\n", loc="left", fontweight="bold")
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=13, color=INK2)
        ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20))
        ax.yaxis.grid(True, color=GRID, lw=1, zorder=0); ax.set_axisbelow(True)
        J[title] = {"control": [sum(ctrl), len(ctrl)], "ours": [sum(ours), len(ours)], "oracle": [sum(orac), len(orac)],
                    "p_ours_vs_control": p1, "p_oracle_vs_its_control": p2}
    axes[0].set_ylabel("Success rate (%)")
    fig.text(0.5, -0.10, "Bars: 95% Wilson intervals. p: exact McNemar test, paired over scenes, vs the same-session control. "
             "\nRead & Compensate = frozen baseline_lr1e5 + linear probes on its own tokens (no retraining); "
             "insert: approach probe + in-hand release compensation; sort: shape-aware probes + contact search. "
             "\nOracle = true approach yaw + true in-hand compensation. Sort pooled p pairs 200 (session, scene) runs; "
             "scene-level = sign test on per-scene totals.", ha="center", fontsize=11.5, color=INK2)
    fig.savefig(OUT / "fig1_main_results.png")
    plt.close(fig)
    return J


# ---------------------------------------------------------------- fig 2
def fig_copy():
    rows = json.load(open("eval_logs/partzoom/r6/perturbed/baseline_lr1e5.json"))["rows"]
    s = json.load(open("../results/r6_copy_slope.json"))["baseline_lr1e5"]
    x = np.array([r["hover_err"] for r in rows]); y = np.array([r["pred_err"] for r in rows])
    fig, ax = plt.subplots(figsize=(7.6, 7))
    ax.plot([-30, 30], [-30, 30], ls="--", color=INK2, lw=1.6, zorder=1)
    ax.axhline(0, color=GRID, lw=1.2, zorder=0)
    ax.scatter(x, y, s=46, color=BASE, alpha=0.55, edgecolor="white", linewidth=0.6, zorder=2)
    ax.text(14, 22.5, "copies the hover\n(slope 1)", fontsize=13.5, color=INK2, ha="center")
    ax.text(16, 2.2, "uses the object\n(slope 0)", fontsize=13.5, color=INK2, ha="center", va="bottom")
    ax.set_xlim(-30, 30); ax.set_ylim(-30, 30); ax.set_aspect("equal")
    ax.set_xlabel("Hover yaw error given to the policy (°)"); ax.set_ylabel("Predicted grasp yaw error (°)")
    ax.set_title("The grasp step copies the hover yaw", loc="left", fontweight="bold")
    ax.text(-28, 26, f"slope {s['slope']:.2f} [{s['slope_ci'][0]:.2f}, {s['slope_ci'][1]:.2f}]\n"
            f"{s['n_episodes']} val episodes × 11 offsets", fontsize=13.5, va="top")
    fig.text(0.5, -0.03, "baseline_lr1e5, insert peg. The hovering gripper is re-rendered at offsets from the demo grasp; "
             "errors mod 90°.", ha="center", fontsize=11.5, color=INK2)
    fig.savefig(OUT / "fig2_copy_slope.png"); plt.close(fig)


# ---------------------------------------------------------------- fig 3
def fig_readout():
    items = [("Policy's own approach\n(baseline_lr1e5)", 10.4, 7.4, 13.7, BASE),
             ("Probe: SAM2 zoom", 2.5, 1.6, 3.8, CEIL),
             ("Probe: CLIP zoom", 3.6, 2.7, 4.6, CEIL),
             ("Probe: CLIP coarse\n(the policy's tokens)", 3.4, 2.5, 4.4, ACCENT)]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for i, (lab, m, lo, hi, col) in enumerate(items):
        ax.barh(i, m, height=0.6, color=col, edgecolor="white", linewidth=2, zorder=2)
        ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], color=INK, capsize=6, lw=1.8, zorder=3)
        ax.text(hi + 0.3, i, f"{m:.1f}°", va="center", fontsize=16, fontweight="bold")
    ax.set_yticks(range(len(items))); ax.set_yticklabels([x[0] for x in items])
    ax.set_xlabel("Mean |yaw error| at kf 0 (°), insert peg, val")
    ax.set_xlim(0, 15.5); ax.xaxis.grid(True, color=GRID, lw=1, zorder=0); ax.set_axisbelow(True)
    ax.set_title("The angle is in the features; the policy doesn't use it", loc="left", fontweight="bold")
    fig.text(0.5, -0.04, "Linear (ridge) probes on box-pooled features of the first observation, mod 90°; 95% bootstrap CIs "
             "over val episodes. The policy's approach is predicted from the same observation.",
             ha="center", fontsize=11.5, color=INK2)
    fig.savefig(OUT / "fig3_angle_readout.png"); plt.close(fig)


# ---------------------------------------------------------------- fig 4
def fig_robust():
    J = json.load(open("../results/r6_probe_robust.json"))
    tab = [("True object box", "probe_guided"), ("Box shifted\nσ = 1 cm", "noise1"), ("Box shifted\nσ = 2 cm", "noise2"),
           ("No box: tokens\nnear predicted\napproach", "radius"), ("No box: all\ntokens", "all")]
    d = json.load(open("../results/r6_probe_robust.json"))

    def kn(key):
        v = d[key]
        for a, b in (("k", "n"), ("successes", "n")):
            if isinstance(v, dict) and a in v and b in v:
                return v[a], v[b]
        s = v["success"] if isinstance(v, dict) else v
        return (int(round(s * 100)), 100) if s <= 1 else (int(s), 100)
    fig, ax = plt.subplots(figsize=(12, 6.4))
    ck, cn = kn("control")
    for i, (lab, key) in enumerate(tab):
        k, n = kn(key); pct = 100 * k / n; lo, hi = wilson(k, n)
        ax.bar(i, pct, width=0.62, color=ACCENT if key != "all" else BASE, edgecolor="white", linewidth=2, zorder=2)
        ax.errorbar(i, pct, yerr=[[pct - lo], [hi - pct]], color=INK, capsize=7, lw=1.8, zorder=3)
        ax.text(i, 3, f"{pct:.0f}%", ha="center", va="bottom", fontsize=17, fontweight="bold", color="white", zorder=4)
    ax.axhline(100 * ck / cn, color=INK2, ls="--", lw=2, zorder=1)
    ax.text(-0.42, 100 * ck / cn - 1.5, f"control (policy alone) {100 * ck / cn:.0f}%", ha="left", va="top", fontsize=14,
            color=INK2, bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=5)
    ax.set_xticks(range(len(tab))); ax.set_xticklabels([t[0] for t in tab], fontsize=14)
    ax.set_ylim(0, 100); ax.set_ylabel("Success rate (%)")
    ax.yaxis.grid(True, color=GRID, lw=1, zorder=0); ax.set_axisbelow(True)
    ax.set_title("Probe-guided approach on insert peg: how good must localization be?", loc="left", fontweight="bold")
    fig.text(0.5, -0.07, "100 test scenes each; 95% Wilson intervals. The probe reads the ring's yaw from the policy's own "
             "tokens; pooling over all tokens (no localization) loses it.", ha="center", fontsize=11.5, color=INK2)
    fig.savefig(OUT / "fig4_insert_robustness.png"); plt.close(fig)
    return {**{lab.replace("\n", " "): kn(key) for lab, key in tab}, "control": (ck, cn)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    J = {"main": fig_main()}
    fig_copy(); fig_readout()
    J["robust"] = fig_robust()
    (OUT / "figures_data.json").write_text(json.dumps(J, indent=1, default=float))
    print(json.dumps(J, indent=1, default=float))


if __name__ == "__main__":
    main()
