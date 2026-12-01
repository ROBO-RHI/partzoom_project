## Read & Compensate (no retraining; `results/read_compensate/report.md`)

Probes on `baseline_lr1e5`'s coarse tokens: the kf-0 approach probe corrects the approach yaw, and an in-hand probe (tokens within 12 cm of the tip, trained on scripted grasps with random in-hand offsets) turns the release keypose by minus the in-hand error. Test episodes 0–99, one session.

| run | insert peg | vs control (only / only, p) | sort shape | vs control (only / only, p) |
|---|---|---|---|---|
| control: policy alone | 63/100 | – | 41/100 | – |
| (a) approach probe | 78/100 | 25 / 10, p = 0.017 | 44/100 | 12 / 9, p = 0.664 |
| (b) approach probe + in-hand compensation | 79/100 | 23 / 7, p = 0.005 | 40/100 | 10 / 11, p = 1.000 |
| (c) oracle approach + oracle in-hand compensation | 75/100 | 23 / 11, p = 0.058 | 54/100 | 20 / 7, p = 0.019 |

In-hand probe, val mean |error|: ring 0.9° (predict-nominal 13.9°), cube 11.7° (predict-nominal 13.5°), prism 4.9° (predict-nominal 25.8°), star 6.2° (predict-nominal 11.2°), moon 7.1° (predict-nominal 19.8°).
Prism: |offset| <= 25 3.6°; |offset| > 25 6.3°.

Step 6 (on `baseline_canon`): gate not passed; not run.
