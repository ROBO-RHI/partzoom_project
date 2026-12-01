"""Summarise quick probes (eval_logs/dart_probe/quick/*.json, plus the full probes for reference):
median follow on rotated views (1 = copies the rotated pre-grasp yaw, 0 = predicts the true grasp) and the
yaw error on the unrotated demo frame (control). The last two columns repeat follow on the views with |delta| >= 15 deg,
where a few degrees of prediction noise matter least. usage: python partzoom/probe_quick.py"""
import glob
import json
from pathlib import Path

import numpy as np

print("| probe file | task | n views | follow median [IQR] | share follow < 0.5 | demo-frame abs. yaw error, median (°) | follow, |δ| ≥ 15°: n, median [IQR] | share < 0.5, |δ| ≥ 15° |")
print("|---|---|---|---|---|---|---|---|")
for f in sorted(glob.glob("eval_logs/dart_probe/*.json")) + sorted(glob.glob("eval_logs/dart_probe/quick/*.json")):
    rows = json.load(open(f))["rows"]
    for t in sorted({r["task"] for r in rows}):
        fo = np.array([r["follow"] for r in rows if r["task"] == t and r["kind"] == "alt"])
        big = np.array([r["follow"] for r in rows if r["task"] == t and r["kind"] == "alt" and abs(r["delta"]) >= 15])
        de = np.abs([r["err_vs_label"] for r in rows if r["task"] == t and r["kind"] == "demo"])
        print(f"| {Path(f).relative_to('eval_logs/dart_probe')} | {t} | {len(fo)} | {np.median(fo):.2f} "
              f"[{np.percentile(fo, 25):.2f}, {np.percentile(fo, 75):.2f}] | {100 * np.mean(fo < 0.5):.0f}% | {np.median(de):.2f} | "
              f"{len(big)}, {np.median(big):.2f} [{np.percentile(big, 25):.2f}, {np.percentile(big, 75):.2f}] | {100 * np.mean(big < 0.5):.0f}% |")
