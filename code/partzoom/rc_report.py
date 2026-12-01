"""Read & Compensate report -> results/read_compensate/{report.md, summary.json, RESULTS_section.md}

usage (from code/): python partzoom/rc_report.py [--dir eval_logs/partzoom/read_comp] [--out ../results/read_compensate]
Runs (each <dir>/<run>/<task>.jsonl, test episodes 0-99, baseline_lr1e5 unless noted):
  control         policy alone (--release_log 1: logs in-hand and release yaw, changes nothing)
  probe_approach  (a) approach yaw from the kf-0 approach probe
  probe_comp      (b) (a) + release turned by the in-hand probe's estimate
  oracle_comp     (c) (b) with the simulator's true approach yaw and true in-hand yaw (ceiling)
  canon_probe_comp  step 6, (b) on baseline_canon with probes refit on its tokens (only if the gate passed)
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from partzoom.canon_report import mcnemar  # noqa

TASKS = ["insert_onto_square_peg", "place_shape_in_shape_sorter"]
TN = {"insert_onto_square_peg": "insert peg", "place_shape_in_shape_sorter": "sort shape"}
SHAPES = ["cube", "cylinder", "triangular_prism", "star", "moon"]
NAME = {"square_ring": "ring", "cube": "cube", "cylinder": "cylinder", "triangular_prism": "prism", "star": "star",
        "moon": "moon"}
RUNS = [("control", "control: policy alone"),
        ("probe_approach", "(a) approach probe"),
        ("probe_comp", "(b) approach probe + in-hand compensation"),
        ("oracle_comp", "(c) oracle approach + oracle in-hand compensation")]
# release yaw tolerance from the drop tests (results/diag2/sort_taxonomy.md); None = free / not measured
TOL = {"cube": 4.0, "triangular_prism": 4.5, "moon": 75.0}
OLD_APPROACH = {"triangular_prism": 16.7, "moon": 18.4, "cube": 4.5, "star": 6.9, "square_ring": 1.6}


def load(d, run, task):
    f = Path(d, run, f"{task}.jsonl")
    if not f.exists():
        return None
    return {r["episode"]: r for r in map(json.loads, open(f))}


def obj(task, r):
    return "square_ring" if task.startswith("insert") else SHAPES[r["variation"]]


def med(x):
    x = [abs(v) for v in x if v is not None]
    return f"{np.median(x):.1f}°" if x else "–"


def pct(k, n):
    return f"{k}/{n}" if n else "–"


def run_metrics(R, task):
    """per object: success, grasp yaw, approach probe error, in-hand at release, release yaw error"""
    out = {}
    for r in R.values():
        o = obj(task, r)
        m = out.setdefault(o, {"n": 0, "succ": 0, "grasp_yaw": [], "aligned": 0, "n_grasp": 0, "approach_probe_err": [],
                               "inhand_true": [], "inhand_probe_err": [], "release_yaw": [], "release_xy": [],
                               "n_release": 0, "release_in_tol": 0})
        m["n"] += 1; m["succ"] += bool(r["success"])
        g = (r.get("grasp") or {}).get("first_target_grasp")
        if g and g.get("yaw_err_deg") is not None:
            m["n_grasp"] += 1; m["grasp_yaw"].append(g["yaw_err_deg"]); m["aligned"] += g["yaw_err_norm"] <= 0.125
        pr = (r.get("oracle") or {}).get("probe") or {}
        if pr.get("probe_err") is not None:
            m["approach_probe_err"].append(pr["probe_err"])
        c = r.get("release_comp") or {}
        rel = c.get("release")
        if rel:
            m["n_release"] += 1
            m["inhand_true"].append(rel["inhand_true"]); m["release_yaw"].append(rel["yaw_err_deg"])
            m["release_xy"].append(rel["xy_err_mm"])
            if o in TOL:
                m["release_in_tol"] += abs(rel["yaw_err_deg"]) <= TOL[o]
            st = [s for s in c.get("steps", []) if s["step"] == rel["step"]]
            if st and st[0].get("probe_err") is not None:
                m["inhand_probe_err"].append(st[0]["probe_err"])
    return out


def merge(ms):
    t = {}
    for m in ms.values():
        for k, v in m.items():
            t[k] = t.get(k, [] if isinstance(v, list) else 0) + v
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="eval_logs/partzoom/read_comp")
    ap.add_argument("--out", default="../results/read_compensate")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pdir = Path(a.dir, "probes/baseline_lr1e5")
    IH = json.loads(Path(pdir, "inhand_probe.json").read_text()) if Path(pdir, "inhand_probe.json").exists() else None
    AP = json.loads(Path(pdir, "approach_probe.json").read_text()) if Path(pdir, "approach_probe.json").exists() else None
    gate = json.loads(Path(a.dir, "step6_gate.json").read_text()) if Path(a.dir, "step6_gate.json").exists() else None
    for f in ["inhand_probe.json", "approach_probe.json"]:
        if Path(pdir, f).exists():
            shutil.copy(Path(pdir, f), out / f)
    RO = {(run, t): load(a.dir, run, t) for run, _ in RUNS + [("canon_probe_comp", "")] for t in TASKS}
    S = {"runs": {}}
    L = []; A = L.append
    A("# Read & Compensate: probes on `baseline_lr1e5`'s tokens, no policy retraining\n")
    A("Generated by `code/partzoom/rc_report.py`. Method: read the object's yaw at kf 0 with a linear probe on the "
      "policy's CLIP-coarse tokens and correct the approach yaw (R6b.4); read the object's yaw in the hand with a "
      "second probe once it is lifted, and turn the release keypose by minus that in-hand error. Both pick, of the "
      "symmetric equivalents, the one nearest the gripper's current yaw. Closed loop on test episodes 0–99, max 12 "
      "steps, all runs in one session.\n")

    # ---------------------------------------------------------------- step 1-2
    A("## 1. In-hand probe (steps 1–2)\n")
    if IH:
        A(f"**Data** (`inhand_collect.py`, no policy): on train scenes 0–99 and val scenes 0–19 of each task, a scripted "
          f"grasp at the demo grasp point turned by a random offset (±25°; prism also ±60° in 3 extra passes, its full "
          f"in-hand range mod 120°), lift, demo transport; observations after the lift (*transport*) and at the "
          f"pre-release pose (*pre_release*), labelled with the simulator's in-hand yaw (object vs gripper minus the "
          f"nominal grip, mod the object's own symmetry). Cylinder skipped (yaw-free); sort train ep 17 skipped (its "
          f"demo never releases). {IH['n_held_lifted']} of {IH['n_total']} observations have the object held and "
          f"lifted > 3 cm; only those are used.\n")
        A("Scripted grasps that held and lifted the object, by offset size (transport observation):\n")
        A("| object | offset | held / scenes |")
        A("|---|---|---|")
        for k, v in IH["grasp_outcomes"].items():
            o, rng = k.split(" |offset| ")
            A(f"| {NAME[o]} | {rng}° | {v['held_lifted']}/{v['n']} |")
        A("")
        A(f"**Probe**: ridge to [sin, cos](2π·θ/P) on the mean of the coarse tokens within "
          f"{IH['radius_m'] * 100:.0f} cm of the gripper tip, one head per object, fit on train (both phases), "
          f"scored on val. *Predict 0* = always the nominal grip (the error with no probe).\n")
        A("| object | P | n train / val | val mean \\|err\\| | median | predict 0: mean | transport: median | pre-release: median |")
        A("|---|---|---|---|---|---|---|---|")
        for o, d in IH["objects"].items():
            A(f"| {NAME[o]} | {d['period']:.0f}° | {d['n_train']} / {d['n_val']} | {d['all']['mean']:.1f}° | "
              f"{d['all']['median']:.1f}° | {d['predict_zero']['mean']:.1f}° | "
              f"{d['by_phase']['transport']['median'] or 0:.1f}° | {d['by_phase']['pre_release']['median'] or 0:.1f}° |")
        p = IH["objects"].get("triangular_prism", {}).get("by_offset")
        if p:
            A("\n**Prism by offset size** (val): " + "; ".join(
                f"{k}: mean {v['mean']:.1f}°, median {v['median']:.1f}° (n = {v['n']})" if v["n"] else f"{k}: n = 0"
                for k, v in p.items()) + ".\n")
        S["inhand_probe"] = IH
    else:
        A("_Not available._\n")

    # ---------------------------------------------------------------- step 3
    A("## 2. Approach probe for sort: pooled vs per shape (step 3)\n")
    if AP:
        A("kf-0 features of the packaged demos (train fit, val score; mod the grasp period, i.e. object + gripper "
          "180°: prism 60°, moon 180°, star 36°, cube 90°). *Pooled* = one probe for the task with each label at "
          "its own period (R6b.4's probe; it already used these periods); *per shape* = one probe per object. *Box* "
          f"= tokens in the padded object box (R6b.4, oracle box); *radius* = tokens within {AP['radius_m'] * 100:.0f} cm "
          "of the box centre. Last column: R6b.4's closed-loop median with the pooled box probe (a different "
          "measure: closed loop, test scenes).\n")
        A("| task | object | box pooled: mean / median | box per shape | radius pooled | radius per shape | R6b.4 closed-loop median |")
        A("|---|---|---|---|---|---|---|")
        for t in TASKS:
            for o in list(AP["box"][t].keys()):
                b, r = AP["box"][t][o], AP["radius"][t][o]
                f = lambda s: f"{s['mean']:.1f}° / {s['median']:.1f}°" if s["n"] and s["mean"] is not None else "–"  # noqa
                nm = "**all**" if o == "all" else NAME[o]
                A(f"| {TN[t]} | {nm} | {f(b['pooled'])} | {f(b['per_shape'])} | {f(r['pooled'])} | {f(r['per_shape'])} | "
                  f"{OLD_APPROACH.get(o, '–') if o != 'all' else '–'}{'°' if o in OLD_APPROACH else ''} |")
        A(f"\nUsed in closed loop: box pooling; sort heads = **{AP['export_choice']['place_shape_in_shape_sorter']}** "
          f"(per shape only if it beats pooled on val overall).\n")
        S["approach_probe"] = AP
    else:
        A("_Not available._\n")

    # ---------------------------------------------------------------- closed loop
    A("## 3. Closed loop (steps 4–5)\n")
    A("| run | insert peg | vs control (only / only, p) | sort shape | vs control (only / only, p) |")
    A("|---|---|---|---|---|")
    for run, label in RUNS:
        cells = []
        for t in TASKS:
            R, C = RO[(run, t)], RO[("control", t)]
            if not R:
                cells += ["–", "–"]; continue
            s = sum(r["success"] for r in R.values())
            cells.append(f"{s}/{len(R)}")
            if run == "control" or not C:
                cells.append("–")
            else:
                eps = sorted(set(R) & set(C))
                x, y, p = mcnemar([R[e]["success"] for e in eps], [C[e]["success"] for e in eps])
                cells.append(f"{x} / {y}, p = {p:.3f}")
                S["runs"].setdefault(run, {})[t] = {"success": s, "n": len(R), "only_run": x, "only_control": y, "p": p}
        A(f"| {label} | " + " | ".join(cells) + " |")
    A("")
    # per shape, sort
    A("**Sort shape, per shape** (success; run only / control only, exact McNemar p):\n")
    A("| shape | " + " | ".join(lab.split(':')[0] for _, lab in RUNS) + " |")
    A("|---|" + "---|" * len(RUNS))
    t = TASKS[1]
    for o in SHAPES:
        row = []
        C = RO[("control", t)]
        for run, _ in RUNS:
            R = RO[(run, t)]
            if not R:
                row.append("–"); continue
            eps = [e for e in sorted(R) if obj(t, R[e]) == o]
            s = sum(R[e]["success"] for e in eps)
            if run == "control" or not C:
                row.append(pct(s, len(eps)))
            else:
                e2 = [e for e in eps if e in C]
                x, y, p = mcnemar([R[e]["success"] for e in e2], [C[e]["success"] for e in e2])
                row.append(f"{s}/{len(eps)} ({x}/{y}, p = {p:.2f})")
        A(f"| {NAME[o]} | " + " | ".join(row) + " |")
    A("")
    # yaw errors
    A("**Yaw errors** (medians of absolute values). *Grasp yaw* = first grasp of the target vs a demo-equivalent "
      "grasp, mod the grasp period (*aligned* ≤ P/8). *Approach probe* = the approach probe's estimate vs the true "
      "object yaw. *In-hand* = true in-hand yaw just before the first release (what compensation must remove). "
      "*In-hand probe* = its estimate vs the truth at that release. *Release yaw* = object yaw at the executed "
      "release keypose vs the expert object there (expert tip at release with the nominal grip), mod the object's "
      "symmetry; *in tol.* = within the drop-test yaw tolerance (cube ±4°, prism ±4.5°, moon ±75°; others not "
      "measured). *Release xy* = the same in mm.\n")
    A("| run | task | object | grasp yaw (aligned) | approach probe | in-hand | in-hand probe | release yaw (in tol.) | release xy |")
    A("|---|---|---|---|---|---|---|---|---|")
    for run, label in RUNS:
        for t in TASKS:
            R = RO[(run, t)]
            if not R:
                continue
            M_ = run_metrics(R, t)
            S["runs"].setdefault(run, {}).setdefault(t, {})["by_object"] = {
                o: {k: (v if not isinstance(v, list) else [float(x) for x in v if x is not None]) for k, v in m.items()}
                for o, m in M_.items()}
            objs = ["square_ring"] if t.startswith("insert") else [o for o in SHAPES if o != "cylinder"]
            for o in objs + ([] if t.startswith("insert") else ["all"]):
                m = merge({k: v for k, v in M_.items() if k != "cylinder"}) if o == "all" else M_.get(o)
                if not m:
                    continue
                tol = pct(m["release_in_tol"], m["n_release"]) if (o in TOL) else "–"
                A(f"| {label.split(':')[0]} | {TN[t]} | {'**all**' if o == 'all' else NAME[o]} | "
                  f"{med(m['grasp_yaw'])} ({pct(m['aligned'], m['n_grasp'])}) | {med(m['approach_probe_err'])} | "
                  f"{med(m['inhand_true'])} | {med(m['inhand_probe_err'])} | {med(m['release_yaw'])} ({tol}) | "
                  f"{med(m['release_xy']).replace('°', ' mm')} |")
    A("")

    # ---------------------------------------------------------------- step 6
    A("## 4. On top of `baseline_canon` (step 6)\n")
    if gate is None:
        A("_Gate not evaluated._\n")
    else:
        why = []
        for k in ["offline", "closed_loop"]:
            for t, v in gate[k].items():
                why.append(f"{k.replace('_', ' ')} {TN[t]}: canon {v['canon']:.1f} vs original {v['orig']:.1f}, "
                           f"p = {v['p']:.3f}")
        A(f"Gate (`rc_decide.py`: canon better on the kf-0 approach error or on success, p < 0.05, either task): "
          f"**{'passed' if gate['run_step6'] else 'not passed'}** ({'; '.join(why)}).\n")
        if gate["run_step6"]:
            A("| task | canon + (b) | canon alone (round 7, other session) |")
            A("|---|---|---|")
            for t in TASKS:
                R = RO[("canon_probe_comp", t)]
                C = load("eval_logs/partzoom/r7", "baseline_canon", t)
                A(f"| {TN[t]} | {pct(sum(r['success'] for r in R.values()), len(R)) if R else '–'} | "
                  f"{pct(sum(r['success'] for r in C.values()), len(C)) if C else '–'} |")
            A("")
        else:
            A("So (b) was not run on `baseline_canon`.\n")
        S["step6_gate"] = gate

    A("## 5. Notes\n")
    A("- Only the **release** keypose is compensated. In a test with the oracle, also turning the transport keypose "
      "applied the correction twice: the policy predicts the release from the turned gripper and follows its yaw.")
    A("- Compensation removes the in-hand error only. The policy's own release-yaw error (predicted release vs the "
      "expert's, typically several degrees) is untouched, so the oracle run (c) is a ceiling for this method, not for "
      "yaw in general.")
    A("- Approach correction keeps the symmetric equivalent nearest the gripper's current yaw (R6b.4 kept the one "
      "nearest the prediction).")
    A("- The approach probe pools over the oracle object box, as R6b.4's main run.")
    (out / "report.md").write_text("\n".join(L) + "\n")
    (out / "summary.json").write_text(json.dumps(S, indent=1))
    # RESULTS.md section: the closed-loop table and headline lines
    sec = ["## Read & Compensate (no retraining; `results/read_compensate/report.md`)\n",
           "Probes on `baseline_lr1e5`'s coarse tokens: the kf-0 approach probe corrects the approach yaw, and an "
           "in-hand probe (tokens within 12 cm of the tip, trained on scripted grasps with random in-hand offsets) "
           "turns the release keypose by minus the in-hand error. Test episodes 0–99, one session.\n"]
    i0 = L.index("## 3. Closed loop (steps 4–5)\n")
    i1 = next(i for i in range(i0 + 1, len(L)) if L[i].startswith("**Sort shape, per shape**"))
    sec += L[i0 + 1:i1]
    if IH:
        sec.append("In-hand probe, val mean |error|: " + ", ".join(
            f"{NAME[o]} {d['all']['mean']:.1f}° (predict-nominal {d['predict_zero']['mean']:.1f}°)"
            for o, d in IH["objects"].items()) + ".")
        p = IH["objects"].get("triangular_prism", {}).get("by_offset")
        if p:
            sec.append("Prism: " + "; ".join(f"{k} {v['mean']:.1f}°" for k, v in p.items() if v["n"]) + ".")
    if gate is not None:
        sec.append(f"\nStep 6 (on `baseline_canon`): gate {'passed' if gate['run_step6'] else 'not passed; not run'}.")
    (out / "RESULTS_section.md").write_text("\n".join(sec) + "\n")
    print("wrote", out / "report.md")


if __name__ == "__main__":
    main()
