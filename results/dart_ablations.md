# DART ablations (RESULTS.md, DART fine-tune, D.4): raw script outputs

Generated 2026-12-01 from `~/3d_diffuser_actor`. The fit test's continuation to 6000/8000 steps (`tmux/fit_long2.sh`) is in the last section; its closed-loop eval at 8000 steps is at the end of that section.

## 1. Loss check (`python partzoom/dart_losscheck.py CKPT data/partzoom/dart8 10`)

60 DART training views (10 demos per task × first 3 views), 16 noise/timestep draws each, identical for both targets. Preference for copying = loss(true grasp target) − loss(copied grasp target).

```
train_logs/partzoom/baseline_lr1e5/last.pth: n=60 mean loss true-label 1.3994  copy-label 0.3891  share of views where true < copy: 0%
train_logs/partzoom/dart_lr1e5/last.pth: n=60 mean loss true-label 1.3404  copy-label 0.4116  share of views where true < copy: 0%
train_logs/partzoom/dart8_p1/last.pth: n=60 mean loss true-label 1.2929  copy-label 0.4774  share of views where true < copy: 0%
train_logs/partzoom/fit_x4/last.pth: n=60 mean loss true-label 1.2413  copy-label 0.5115  share of views where true < copy: 0%
train_logs/partzoom/fit_x4_s2000/last.pth: n=60 mean loss true-label 1.1811  copy-label 0.6186  share of views where true < copy: 2%
train_logs/partzoom/fit_x4_s4000/last.pth: n=60 mean loss true-label 1.0621  copy-label 0.7296  share of views where true < copy: 8%
train_logs/partzoom/fit_rh/last.pth: n=60 mean loss true-label 1.1102  copy-label 0.8061  share of views where true < copy: 12%
```

## 2. Probes (`python partzoom/probe_quick.py`)

Files under `quick/` use 1 seed and 20 demos per task on `dart8` training views (`--limit 20`), or all held-out `dart_val` views (`_val`, `_val1`). `dart8_s2000` is `dart8_p1` at step 2000. The other files are the full D.3 probes.

| probe file | task | n views | follow median [IQR] | share follow < 0.5 | demo-frame abs. yaw error, median (°) | follow, |δ| ≥ 15°: n, median [IQR] | share < 0.5, |δ| ≥ 15° |
|---|---|---|---|---|---|---|---|
| baseline_lr1e5_train.json | insert_onto_square_peg | 400 | 1.01 [0.94, 1.07] | 0% | 0.64 | 174, 1.01 [0.96, 1.04] | 0% |
| baseline_lr1e5_train.json | place_shape_in_shape_sorter | 306 | 1.00 [0.94, 1.06] | 0% | 0.78 | 98, 0.99 [0.96, 1.03] | 0% |
| baseline_lr1e5_val.json | insert_onto_square_peg | 80 | 0.97 [0.92, 1.04] | 0% | 0.63 | 36, 0.96 [0.92, 1.01] | 0% |
| baseline_lr1e5_val.json | place_shape_in_shape_sorter | 68 | 0.99 [0.93, 1.04] | 1% | 0.64 | 20, 0.97 [0.94, 1.01] | 0% |
| dart_lr1e5_train.json | insert_onto_square_peg | 400 | 1.01 [0.93, 1.08] | 1% | 1.06 | 174, 1.00 [0.94, 1.05] | 0% |
| dart_lr1e5_train.json | place_shape_in_shape_sorter | 306 | 0.99 [0.90, 1.07] | 0% | 1.00 | 98, 0.99 [0.95, 1.04] | 0% |
| dart_lr1e5_val.json | insert_onto_square_peg | 80 | 0.98 [0.88, 1.06] | 0% | 0.85 | 36, 0.98 [0.92, 1.03] | 0% |
| dart_lr1e5_val.json | place_shape_in_shape_sorter | 68 | 0.99 [0.87, 1.08] | 3% | 1.03 | 20, 0.99 [0.96, 1.01] | 0% |
| quick/baseline_lr1e5_dart8_train.json | insert_onto_square_peg | 160 | 1.00 [0.96, 1.05] | 0% | 0.88 | 76, 1.00 [0.97, 1.04] | 0% |
| quick/baseline_lr1e5_dart8_train.json | place_shape_in_shape_sorter | 158 | 1.00 [0.94, 1.05] | 2% | 0.76 | 51, 0.99 [0.95, 1.02] | 0% |
| quick/baseline_lr1e5_val1.json | insert_onto_square_peg | 40 | 0.97 [0.92, 1.05] | 0% | 0.69 | 18, 0.96 [0.93, 1.00] | 0% |
| quick/baseline_lr1e5_val1.json | place_shape_in_shape_sorter | 34 | 0.98 [0.92, 1.05] | 0% | 0.61 | 10, 0.96 [0.94, 1.01] | 0% |
| quick/dart8_p1_train.json | insert_onto_square_peg | 160 | 0.98 [0.87, 1.10] | 3% | 1.57 | 76, 0.98 [0.91, 1.04] | 0% |
| quick/dart8_p1_train.json | place_shape_in_shape_sorter | 158 | 0.97 [0.86, 1.09] | 3% | 1.76 | 51, 0.98 [0.91, 1.04] | 0% |
| quick/dart8_s2000_train.json | insert_onto_square_peg | 160 | 0.97 [0.89, 1.06] | 4% | 1.31 | 76, 0.97 [0.92, 1.03] | 0% |
| quick/dart8_s2000_train.json | place_shape_in_shape_sorter | 158 | 0.98 [0.89, 1.08] | 3% | 1.22 | 51, 1.00 [0.91, 1.04] | 0% |
| quick/fit_rh_train.json | insert_onto_square_peg | 160 | 0.97 [0.23, 1.47] | 36% | 8.19 | 76, 0.97 [0.38, 1.32] | 30% |
| quick/fit_rh_train.json | place_shape_in_shape_sorter | 158 | 0.76 [0.23, 1.22] | 33% | 6.58 | 51, 0.94 [0.65, 1.13] | 6% |
| quick/fit_rh_val.json | insert_onto_square_peg | 40 | 0.89 [0.53, 1.64] | 25% | 6.76 | 18, 0.91 [0.57, 1.37] | 22% |
| quick/fit_rh_val.json | place_shape_in_shape_sorter | 34 | 0.87 [0.56, 2.31] | 24% | 7.55 | 10, 0.68 [0.59, 0.90] | 20% |
| quick/fit_x4_s2000_train.json | insert_onto_square_peg | 160 | 0.96 [0.78, 1.14] | 9% | 2.86 | 76, 0.97 [0.83, 1.12] | 0% |
| quick/fit_x4_s2000_train.json | place_shape_in_shape_sorter | 158 | 0.92 [0.79, 1.14] | 7% | 2.48 | 51, 0.92 [0.84, 1.13] | 0% |
| quick/fit_x4_s2000_val.json | insert_onto_square_peg | 40 | 1.03 [0.78, 1.19] | 8% | 1.67 | 18, 0.94 [0.81, 1.08] | 0% |
| quick/fit_x4_s2000_val.json | place_shape_in_shape_sorter | 34 | 0.98 [0.75, 1.11] | 12% | 1.73 | 10, 0.92 [0.81, 1.01] | 0% |
| quick/fit_x4_s4000_train.json | insert_onto_square_peg | 160 | 0.92 [0.49, 1.48] | 26% | 5.18 | 76, 0.82 [0.52, 1.30] | 21% |
| quick/fit_x4_s4000_train.json | place_shape_in_shape_sorter | 158 | 0.91 [0.49, 1.16] | 26% | 3.97 | 51, 0.90 [0.79, 1.04] | 8% |
| quick/fit_x4_s4000_val.json | insert_onto_square_peg | 40 | 0.97 [0.56, 1.75] | 22% | 6.13 | 18, 0.89 [0.74, 1.28] | 11% |
| quick/fit_x4_s4000_val.json | place_shape_in_shape_sorter | 34 | 0.88 [0.62, 1.58] | 18% | 3.36 | 10, 0.68 [0.62, 0.87] | 10% |
| quick/fit_x4_train.json | insert_onto_square_peg | 160 | 1.00 [0.88, 1.14] | 5% | 1.46 | 76, 1.01 [0.93, 1.08] | 0% |
| quick/fit_x4_train.json | place_shape_in_shape_sorter | 158 | 1.00 [0.85, 1.09] | 6% | 1.89 | 51, 0.99 [0.90, 1.07] | 0% |
| quick/fit_x4_val.json | insert_onto_square_peg | 40 | 1.00 [0.83, 1.09] | 5% | 0.88 | 18, 0.99 [0.86, 1.01] | 0% |
| quick/fit_x4_val.json | place_shape_in_shape_sorter | 34 | 0.97 [0.78, 1.19] | 6% | 1.06 | 10, 0.94 [0.90, 0.99] | 0% |

## 3. `dart8_p1` closed loop (`python partzoom/dart_summary.py dart8_p1`)

### 1. Closed-loop success, 100 test scenes per task (episodes 0–99)

| task | `baseline_lr1e5` | `dart8_p1` | Δ (wins/losses, McNemar p) |
|---|---|---|---|
| insert_onto_square_peg | 59/100 [49–68] | 49/100 [39–59] | -10 (10/20, 0.099) |
| place_shape_in_shape_sorter | 38/100 [29–48] | 44/100 [35–54] | +6 (13/7, 0.26) |
| slide_block_to_color_target | 97/100 [92–99] | 95/100 [89–98] | -2 (2/4, 0.69) |
| **pooled** | 194/300 | 188/300 | -2.0 (25/31, 0.5) |

### 2. Closed-loop grasp yaw error (object yaw in the gripper before the fingers close, vs the expert grasp)

Same scenes, copying-test runs with δ = 0 (stop after the grasp). Cylinder excluded.

| task | n | `baseline_lr1e5` median abs. (°) [p90] | `dart8_p1` median abs. (°) [p90] | share of scenes < 5°: baseline / DART | paired Wilcoxon p |
|---|---|---|---|---|---|
| insert_onto_square_peg | 100 | 5.8 [20.8] | 6.7 [22.7] | 47% / 44% | 0.67 |
| place_shape_in_shape_sorter | 83 | 18.9 [81.4] | 23.7 [71.2] | 13% / 14% | 0.28 |
| – cube | 21 | 8.0 | 8.0 | 24% / 33% | |
| – moon | 20 | 54.2 | 66.3 | 10% / 20% | |
| – star | 19 | 21.3 | 23.7 | 11% / 0% | |
| – triangular_prism | 23 | 33.7 | 34.9 | 9% / 4% | |

### 3. Copying test: share of a ±10° pre-grasp rotation kept by the grasp (median slope [IQR])

| task | δ | `baseline_lr1e5` | `dart8_p1` |
|---|---|---|---|
| insert_onto_square_peg | +10° | 1.00 [0.91, 1.12] | 1.00 [0.89, 1.15] |
| insert_onto_square_peg | −10° | 1.03 [0.91, 1.14] | 1.00 [0.87, 1.09] |
| place_shape_in_shape_sorter | +10° | 0.91 [0.72, 1.07] | 0.98 [0.80, 1.14] |
| place_shape_in_shape_sorter | −10° | 0.99 [0.81, 1.11] | 1.00 [0.83, 1.22] |

## 4. Pre-grasp (kf0) yaw: sampling noise or bias? (`python partzoom/kf0_seed_spread.py released baseline_lr1e5 dart_lr1e5`)

Offline pose dumps (results/offline_sym), 2 seeds per held-out demo; median abs. yaw error in degrees, modulo the effective symmetry (cylinder excluded).

| model | task | demos | one sample | mean of 2 samples | sample-to-sample difference |
|---|---|---|---|---|---|
| `released` | insert_onto_square_peg | 20 | 7.2 | 7.3 | 1.1 |
| `released` | place_shape_in_shape_sorter | 17 | 11.3 | 11.1 | 1.6 |
| `baseline_lr1e5` | insert_onto_square_peg | 20 | 7.0 | 7.6 | 9.4 |
| `baseline_lr1e5` | place_shape_in_shape_sorter | 17 | 10.9 | 11.3 | 4.1 |
| `dart_lr1e5` | insert_onto_square_peg | 20 | 8.3 | 6.9 | 6.2 |
| `dart_lr1e5` | place_shape_in_shape_sorter | 17 | 11.6 | 10.6 | 7.6 |

## Continuation to 6000 and 8000 steps (`tmux/fit_long2.sh`)

Loss check (`results/losscheck/losscheck_fit_x4_s{6000,8000}.log`):

```
train_logs/partzoom/fit_x4_s6000/last.pth: n=60 mean loss true-label 1.0531  copy-label 0.7805  share of views where true < copy: 3%
train_logs/partzoom/fit_x4_s8000/last.pth: n=60 mean loss true-label 1.0005  copy-label 0.7730  share of views where true < copy: 10%
```

Probe (`probe_quick.py`, `results/dart_probe/quick/`):

| probe file | task | n views | follow median [IQR] | share follow < 0.5 | demo-frame abs. yaw error, median (°) | follow, \|δ\| ≥ 15°: n, median [IQR] | share < 0.5, \|δ\| ≥ 15° |
|---|---|---|---|---|---|---|---|
| quick/fit_x4_s6000_val.json | insert_onto_square_peg | 40 | 0.99 [0.38, 1.90] | 28% | 7.32 | 18, 1.05 [0.80, 1.55] | 17% |
| quick/fit_x4_s6000_val.json | place_shape_in_shape_sorter | 34 | 0.70 [0.38, 1.22] | 35% | 4.33 | 10, 0.63 [0.49, 0.87] | 40% |
| quick/fit_x4_s8000_train.json | insert_onto_square_peg | 160 | 0.58 [-0.18, 1.37] | 45% | 12.16 | 76, 0.58 [-0.07, 1.01] | 46% |
| quick/fit_x4_s8000_train.json | place_shape_in_shape_sorter | 158 | 0.70 [-0.25, 0.96] | 41% | 5.87 | 51, 0.80 [0.58, 0.95] | 20% |
| quick/fit_x4_s8000_val.json | insert_onto_square_peg | 40 | 1.18 [0.37, 1.89] | 32% | 10.22 | 18, 1.18 [0.52, 1.53] | 22% |
| quick/fit_x4_s8000_val.json | place_shape_in_shape_sorter | 34 | 0.75 [0.14, 1.31] | 41% | 5.33 | 10, 0.72 [0.45, 0.89] | 40% |

Closed loop at 8000 steps (`partzoom/dart_summary.py fit_x4_s8000`; rollouts in `results/rollouts/fit_x4_s8000/`, copying test in `results/copy/fit_x4_s8000/`):

### 1. Closed-loop success, 100 test scenes per task (episodes 0–99)

| task | `baseline_lr1e5` | `fit_x4_s8000` | Δ (wins/losses, McNemar p) |
|---|---|---|---|
| insert_onto_square_peg | 59/100 [49–68] | 43/100 [34–53] | -16 (14/30, 0.023) |
| place_shape_in_shape_sorter | 38/100 [29–48] | 30/100 [22–40] | -8 (12/20, 0.22) |
| slide_block_to_color_target | – | (missing) | |
| **pooled** | 97/200 | 73/200 | -12.0 (26/50, 0.0079) |

### 2. Closed-loop grasp yaw error (object yaw in the gripper before the fingers close, vs the expert grasp)

Same scenes, copying-test runs with δ = 0 (stop after the grasp). Cylinder excluded.

| task | n | `baseline_lr1e5` median abs. (°) [p90] | `fit_x4_s8000` median abs. (°) [p90] | share of scenes < 5°: baseline / DART | paired Wilcoxon p |
|---|---|---|---|---|---|
| insert_onto_square_peg | 100 | 5.8 [20.8] | 14.0 [35.5] | 47% / 20% | 1.4e-06 |

### 3. Copying test: share of a ±10° pre-grasp rotation kept by the grasp (median slope [IQR])

| task | δ | `baseline_lr1e5` | `fit_x4_s8000` |
|---|---|---|---|
| insert_onto_square_peg | +10° | 1.00 [0.91, 1.12] | 0.80 [0.37, 1.32] |
| insert_onto_square_peg | −10° | 1.03 [0.91, 1.14] | 0.87 [0.47, 1.18] |
| place_shape_in_shape_sorter | +10° | 0.91 [0.72, 1.07] | – |
| place_shape_in_shape_sorter | −10° | 0.99 [0.81, 1.11] | – |
