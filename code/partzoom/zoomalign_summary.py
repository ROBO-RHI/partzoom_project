"""Aligned-approach check (tmux/zoom_align.sh): does part focus / zoom / c2f beat the baseline once the pre-grasp yaw
is aligned to the object (comp_eval.py --pre_delta align, privileged)? Paired McNemar on the same 100 scenes, plus the
grasp yaw deviation before the fingers close. Run from ~/3d_diffuser_actor. usage: python partzoom/zoomalign_summary.py"""
import json,numpy as np
from scipy.stats import binomtest
def load(f): return {r["episode"]:r for r in map(json.loads,open(f))}
def mc(A,B):
    ks=sorted(set(A)&set(B)); w=sum(A[k]["success"] and not B[k]["success"] for k in ks); l=sum(B[k]["success"] and not A[k]["success"] for k in ks)
    return len(ks),sum(A[k]["success"] for k in ks),sum(B[k]["success"] for k in ks),w,l,(binomtest(w,w+l).pvalue if w+l else 1.0)
for T in ["insert_onto_square_peg","place_shape_in_shape_sorter"]:
    F={("baseline_lr1e5","none"):f"eval_logs/comp/none_{T}.jsonl",("baseline_lr1e5","align"):f"eval_logs/copy/pre_align_{T}.jsonl"}
    for m in ["both_lr1e5","c2f_lr1e5"]:
        for c in ["none","align"]: F[(m,c)]=f"eval_logs/zoomalign/{m}/{c}_{T}.jsonl"
    D={k:load(v) for k,v in F.items()}
    print(f"\n### {T}")
    print("| model | no oracle | aligned approach (oracle) | oracle gain (wins/losses, p) |")
    for m in ["baseline_lr1e5","both_lr1e5","c2f_lr1e5"]:
        n,a,b,w,l,p=mc(D[(m,"align")],D[(m,"none")])
        print(f"| {m} | {b}/{n} | {a}/{n} | {a-b:+d} ({w}/{l}, {p:.2g}) |")
    print("| vs baseline_lr1e5 | condition | Δ (wins/losses, p) |")
    for m in ["both_lr1e5","c2f_lr1e5"]:
        for c in ["none","align"]:
            n,a,b,w,l,p=mc(D[(m,c)],D[("baseline_lr1e5",c)])
            print(f"| {m} | {c} | {a-b:+d} ({w}/{l}, {p:.2g}) |")
    print("grasp yaw dev (before close), median abs / share>3deg; success:")
    for k,R in D.items():
        y=np.abs([r["grasp"]["before"]["yaw_dev_deg"] for r in R.values() if r.get("grasp")])
        print(f"  {k}: n={len(R)} grasp n={len(y)} med {np.median(y):.1f} >3: {np.mean(y>3):.0%}; fails {dict((t,sum(r['fail_type']==t for r in R.values())) for t in set(r['fail_type'] for r in R.values()))}")
