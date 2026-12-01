"""Sort replication of (f): session 5 (fresh control + (f)) next to session 4, and pooled over both.

Per shape: successes per arm and session; exact McNemar (f) vs the same-session control, per session and pooled over
the 200 (session, scene) pairs. The pooled McNemar counts each test scene twice, so it treats the two sessions'
outcomes for one scene as independent; as a check that does not, a scene-level exact sign test on
d = [(f) successes - control successes] summed over the two sessions (scenes with d = 0 dropped).
Control-vs-control agreement across sessions measures the run-to-run noise on identical scenes.
-> results/read_compensate/replication.md/.json, and a block inside RESULTS.md's RC section.
usage (from code/): python partzoom/rc_report_rep.py
"""
import json
import re
import sys
from pathlib import Path

from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from partzoom.canon_report import mcnemar  # noqa
from partzoom.rc_report import NAME, SHAPES, load  # noqa

T = "place_shape_in_shape_sorter"
R = "eval_logs/partzoom/read_comp"
OUT = Path("../results/read_compensate")


def main():
    S = {s: {a: load(f"{R}/{s}", a, T) for a in ("control", "refit_search")} for s in ("session4", "session5")}
    for s, d in S.items():
        assert all(v is not None and len(v) == 100 for v in d.values()), (s, {a: v and len(v) for a, v in d.items()})
    var = {e: r["variation"] for e, r in S["session4"]["control"].items()}
    L, J = [], {}
    A = L.append
    A("# Sort replication of (f): two same-session pairs\n")
    A("Sort shape, test scenes 0–99, `baseline_lr1e5`, `--grasp_metrics`. Each session runs the control (policy alone) "
      "and (f) (star and moon uncorrected; cube: refit approach probe; prism: refit approach probe + in-hand "
      "compensation; contact search for cube and prism) side by side with identical arguments; session 4 is the "
      "original (f) run, session 5 the replication. p: exact McNemar, (f) vs the same-session control, paired over "
      "scenes (*only/only* = scenes only that arm solved). *Pooled* pairs the 200 (session, scene) runs; "
      "*scene-level* is an exact sign test over scenes on the two-session total, which does not treat a scene's two "
      "runs as independent.\n")
    A("| shape | n | s4 control | s4 (f) | s4: only/only, p | s5 control | s5 (f) | s5: only/only, p | "
      "pooled control | pooled (f) | pooled: only/only, p | scene-level: better/worse, p |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for o in SHAPES + ["all"]:
        eps = [e for e in sorted(var) if o == "all" or SHAPES[var[e]] == o]
        row, pc, pf = {"n": len(eps)}, [], []
        for s in ("session4", "session5"):
            c = [S[s]["control"][e]["success"] for e in eps]; f = [S[s]["refit_search"][e]["success"] for e in eps]
            x, y, p = mcnemar(f, c)
            row[s] = {"control": sum(c), "f": sum(f), "f_only": x, "control_only": y, "p": p}
            pc += c; pf += f
        x, y, p = mcnemar(pf, pc)
        row["pooled"] = {"control": sum(pc), "f": sum(pf), "n": len(pc), "f_only": x, "control_only": y, "p": p}
        d = [sum(S[s]["refit_search"][e]["success"] - S[s]["control"][e]["success"] for s in S) for e in eps]
        b, w = sum(v > 0 for v in d), sum(v < 0 for v in d)
        row["scene_level"] = {"better": b, "worse": w, "p": binomtest(b, b + w).pvalue if b + w else 1.0}
        J[o] = row
        s4, s5, po, sl = row["session4"], row["session5"], row["pooled"], row["scene_level"]
        nm = NAME.get(o, "**all**")
        A(f"| {nm} | {len(eps)} | {s4['control']} | {s4['f']} | {s4['f_only']}/{s4['control_only']}, p = {s4['p']:.3f} | "
          f"{s5['control']} | {s5['f']} | {s5['f_only']}/{s5['control_only']}, p = {s5['p']:.3f} | "
          f"{po['control']}/{po['n']} | {po['f']}/{po['n']} | {po['f_only']}/{po['control_only']}, p = {po['p']:.3g} | "
          f"{sl['better']}/{sl['worse']}, p = {sl['p']:.3g} |")
    A("\n**Run-to-run noise on identical scenes** (same arm, session 4 vs session 5): ")
    noise = {}
    for a, lab in (("control", "control"), ("refit_search", "(f)")):
        eps = sorted(var)
        agree = sum(S["session4"][a][e]["success"] == S["session5"][a][e]["success"] for e in eps)
        x, y, p = mcnemar([S["session4"][a][e]["success"] for e in eps], [S["session5"][a][e]["success"] for e in eps])
        noise[a] = {"agree": agree, "s4_only": x, "s5_only": y, "p": p}
        A(f"- {lab}: same outcome on {agree}/100 scenes; s4-only {x}, s5-only {y} (p = {p:.2f}).")
    J["noise"] = noise
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "replication.md").write_text("\n".join(L) + "\n")
    (OUT / "replication.json").write_text(json.dumps(J, indent=1))
    # RESULTS.md: a sub-block inside the RC section (replaced on re-run)
    a_, po, sl = J["all"], J["all"]["pooled"], J["all"]["scene_level"]
    pr, cu = J["triangular_prism"]["pooled"], J["cube"]["pooled"]
    blk = ("<!-- RCREP:BEGIN -->\n**Sort replication of (f)** (`results/read_compensate/replication.md`): two "
           "same-session pairs on test 0–99. Session 4: control "
           f"{a_['session4']['control']} vs (f) {a_['session4']['f']} (p = {a_['session4']['p']:.3f}); session 5: control "
           f"{a_['session5']['control']} vs (f) {a_['session5']['f']} (p = {a_['session5']['p']:.3f}). Pooled: "
           f"{po['control']}/200 vs {po['f']}/200, {po['f_only']}/{po['control_only']}, McNemar p = {po['p']:.2g}; "
           f"scene-level sign test {sl['better']}/{sl['worse']}, p = {sl['p']:.2g}. Cube pooled {cu['control']} vs "
           f"{cu['f']} (p = {cu['p']:.2g}); prism {pr['control']} vs {pr['f']} (p = {pr['p']:.2g}).\n<!-- RCREP:END -->")
    res = Path("../RESULTS.md"); t = res.read_text()
    if "<!-- RCREP:BEGIN -->" in t:
        t = re.sub(r"<!-- RCREP:BEGIN -->.*?<!-- RCREP:END -->", lambda m: blk, t, flags=re.S)
    else:
        t = t.replace("<!-- RC:END -->", blk + "\n<!-- RC:END -->")
    res.write_text(t)
    print("\n".join(L))


if __name__ == "__main__":
    main()
