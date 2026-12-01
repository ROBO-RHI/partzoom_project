"""Read & Compensate step 6 gate: does baseline_canon beat baseline_lr1e5 (round 7, results/r7_canon.md)?
YES if, for insert or sort, either
  offline: the paired kf-0 approach error (mod grasp period, both seeds per arm) is lower for canon with
           Wilcoxon p < 0.05, or
  closed loop: canon has more successes, pooled over the 2 seed pairs, with exact McNemar p < 0.05.
Writes eval_logs/partzoom/read_comp/step6_gate.json and prints YES or NO.
"""
import collections, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from partzoom.canon_report import ARMS, PAIRS, TASKS, load_offline, load_rollouts, mcnemar  # noqa

OFF = load_offline("eval_logs/partzoom/r7/offline"); RO = load_rollouts("eval_logs/partzoom/r7")
J = {"offline": {}, "closed_loop": {}}
yes = False
for t in TASKS:
    v = {}
    for arm, ms in ARMS.items():
        per = collections.defaultdict(list)
        for m in ms:
            for r in OFF.get(m, []):
                if r["task"] == t:
                    per[(r["episode"], r["seed"])].append(r["err_grasp"])
        v[arm] = {k: np.mean(x) for k, x in per.items() if len(x) == len(ms)}
    ks = sorted(set(v["canonical labels"]) & set(v["original labels"]))
    if len(ks) >= 5:
        c = np.array([v["canonical labels"][k] for k in ks]); o = np.array([v["original labels"][k] for k in ks])
        p = float(wilcoxon(c, o).pvalue) if np.any(c != o) else 1.0
        win = bool(c.mean() < o.mean() and p < 0.05)
        J["offline"][t] = {"n": len(ks), "canon": float(c.mean()), "orig": float(o.mean()), "p": p, "canon_better": win}
        yes |= win
    pa, pb = [], []
    for cm, om in PAIRS:
        Rc, Ro = RO.get((cm, t)), RO.get((om, t))
        if Rc and Ro:
            eps = sorted(set(Rc) & set(Ro))
            pa += [Rc[e]["success"] for e in eps]; pb += [Ro[e]["success"] for e in eps]
    if pa:
        x, y, p = mcnemar(pa, pb)
        win = bool(sum(pa) > sum(pb) and p < 0.05)
        J["closed_loop"][t] = {"n": len(pa), "canon": int(sum(pa)), "orig": int(sum(pb)), "canon_only": x, "orig_only": y,
                               "p": float(p), "canon_better": win}
        yes |= win
J["run_step6"] = bool(yes)
Path("eval_logs/partzoom/read_comp").mkdir(parents=True, exist_ok=True)
Path("eval_logs/partzoom/read_comp/step6_gate.json").write_text(json.dumps(J, indent=1))
print(json.dumps(J))
print("YES" if yes else "NO")
