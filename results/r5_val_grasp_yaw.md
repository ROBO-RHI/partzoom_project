# Round 5: offline val (lr 1e-5, 4000 it)

Position and rotation errors over all val keyframes; grasp yaw over grasp keyframes (predicted vs demo grasp, modulo symmetry; cylinder excluded). Aligned = |err| ≤ P/8. Normalised = |err|/(P/2), 0.5 for a random yaw.

## Per model

| model | task | keyframes | pos mean / median (cm) | rot mean / median (°) | grasps (yaw-defined) | grasp yaw mean / median abs (°) | aligned | normalised [95% CI] |
|---|---|---|---|---|---|---|---|---|
| `baseline_lr1e5` | insert peg | 200 | 0.36 / 0.09 | 19.45 / 1.31 | 40 | 0.8 / 0.7 | 40/40 (100%) | 0.019 [0.015, 0.023] |
| `baseline_lr1e5` | sort shape | 198 | 0.38 / 0.14 | 18.77 / 1.71 | 34 | 1.0 / 1.0 | 34/34 (100%) | 0.034 [0.023, 0.045] |
| `baseline_lr1e5` | slide block | 122 | 0.17 / 0.14 | 0.89 / 0.75 | 0 | – | – | – |
| `baseline_lr1e5_s1` | insert peg | 200 | 0.34 / 0.08 | 20.82 / 1.34 | 40 | 0.9 / 0.7 | 40/40 (100%) | 0.019 [0.015, 0.023] |
| `baseline_lr1e5_s1` | sort shape | 198 | 0.34 / 0.14 | 16.86 / 1.58 | 34 | 0.9 / 0.6 | 34/34 (100%) | 0.032 [0.021, 0.044] |
| `baseline_lr1e5_s1` | slide block | 122 | 0.14 / 0.12 | 0.69 / 0.51 | 0 | – | – | – |
| `both_lr1e5` | insert peg | 200 | 0.20 / 0.10 | 20.34 / 1.93 | 40 | 1.3 / 0.9 | 40/40 (100%) | 0.029 [0.022, 0.037] |
| `both_lr1e5` | sort shape | 198 | 0.40 / 0.18 | 18.77 / 2.71 | 34 | 1.8 / 1.6 | 34/34 (100%) | 0.058 [0.044, 0.073] |
| `both_lr1e5` | slide block | 122 | 0.25 / 0.20 | 0.95 / 0.74 | 0 | – | – | – |
| `zoom_xattn` | insert peg | 200 | 0.19 / 0.11 | 21.60 / 1.83 | 40 | 1.2 / 0.6 | 40/40 (100%) | 0.026 [0.017, 0.037] |
| `zoom_xattn` | sort shape | 198 | 0.48 / 0.15 | 18.74 / 2.38 | 34 | 2.2 / 1.8 | 34/34 (100%) | 0.067 [0.051, 0.085] |
| `zoom_xattn` | slide block | 122 | 0.24 / 0.19 | 0.97 / 0.71 | 0 | – | – | – |
| `grasp_zoom_xattn` | insert peg | 200 | 0.17 / 0.10 | 23.37 / 2.85 | 40 | 2.3 / 1.7 | 39/40 (98%) | 0.050 [0.036, 0.067] |
| `grasp_zoom_xattn` | sort shape | 198 | 0.37 / 0.17 | 19.13 / 3.00 | 34 | 3.1 / 2.2 | 32/34 (94%) | 0.097 [0.067, 0.133] |
| `grasp_zoom_xattn` | slide block | 122 | 0.21 / 0.18 | 1.08 / 0.78 | 0 | – | – | – |

## Paired changes (new vs ref, identical inputs)

Δ% = (mean_new − mean_ref) / mean_ref. Wilcoxon signed-rank on per-prediction errors.

| new vs ref | task | metric | n | ref mean | new mean | Δ% mean | ref median | new median | Δ% median | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|---|---|
| `baseline_lr1e5_s1` vs `baseline_lr1e5` | insert peg | position (cm) | 200 | 0.36 | 0.34 | -5.9% | 0.09 | 0.08 | -8.7% | 0.019 |
| `baseline_lr1e5_s1` vs `baseline_lr1e5` | insert peg | rotation (°) | 200 | 19.45 | 20.82 | +7.1% | 1.31 | 1.34 | +2.3% | 0.484 |
| `baseline_lr1e5_s1` vs `baseline_lr1e5` | insert peg | grasp yaw abs (°) | 40 | 0.84 | 0.85 | +0.7% | 0.71 | 0.70 | -0.8% | 0.995 |
| `baseline_lr1e5_s1` vs `baseline_lr1e5` | sort shape | position (cm) | 198 | 0.38 | 0.34 | -8.3% | 0.14 | 0.14 | -3.0% | 0.053 |
| `baseline_lr1e5_s1` vs `baseline_lr1e5` | sort shape | rotation (°) | 198 | 18.77 | 16.86 | -10.2% | 1.71 | 1.58 | -7.5% | 0.262 |
| `baseline_lr1e5_s1` vs `baseline_lr1e5` | sort shape | grasp yaw abs (°) | 34 | 0.97 | 0.95 | -2.4% | 0.96 | 0.56 | -42.0% | 0.813 |
| `baseline_lr1e5_s1` vs `baseline_lr1e5` | slide block | position (cm) | 122 | 0.17 | 0.14 | -16.2% | 0.14 | 0.12 | -9.2% | 0.008 |
| `baseline_lr1e5_s1` vs `baseline_lr1e5` | slide block | rotation (°) | 122 | 0.89 | 0.69 | -22.8% | 0.75 | 0.51 | -31.1% | 0.000 |
| `zoom_xattn` vs `both_lr1e5` | insert peg | position (cm) | 200 | 0.20 | 0.19 | -5.1% | 0.10 | 0.11 | +3.5% | 0.027 |
| `zoom_xattn` vs `both_lr1e5` | insert peg | rotation (°) | 200 | 20.34 | 21.60 | +6.2% | 1.93 | 1.83 | -5.5% | 0.102 |
| `zoom_xattn` vs `both_lr1e5` | insert peg | grasp yaw abs (°) | 40 | 1.31 | 1.17 | -10.7% | 0.90 | 0.65 | -28.2% | 0.361 |
| `zoom_xattn` vs `both_lr1e5` | sort shape | position (cm) | 198 | 0.40 | 0.48 | +19.6% | 0.18 | 0.15 | -18.4% | 0.016 |
| `zoom_xattn` vs `both_lr1e5` | sort shape | rotation (°) | 198 | 18.77 | 18.74 | -0.2% | 2.71 | 2.38 | -12.3% | 0.648 |
| `zoom_xattn` vs `both_lr1e5` | sort shape | grasp yaw abs (°) | 34 | 1.85 | 2.24 | +21.3% | 1.55 | 1.80 | +15.7% | 0.072 |
| `zoom_xattn` vs `both_lr1e5` | slide block | position (cm) | 122 | 0.25 | 0.24 | -1.9% | 0.20 | 0.19 | -1.9% | 0.940 |
| `zoom_xattn` vs `both_lr1e5` | slide block | rotation (°) | 122 | 0.95 | 0.97 | +1.6% | 0.74 | 0.71 | -4.1% | 0.960 |
| `grasp_zoom_xattn` vs `zoom_xattn` | insert peg | position (cm) | 200 | 0.19 | 0.17 | -6.1% | 0.11 | 0.10 | -3.4% | 0.134 |
| `grasp_zoom_xattn` vs `zoom_xattn` | insert peg | rotation (°) | 200 | 21.60 | 23.37 | +8.2% | 1.83 | 2.85 | +55.9% | 0.000 |
| `grasp_zoom_xattn` vs `zoom_xattn` | insert peg | grasp yaw abs (°) | 40 | 1.17 | 2.27 | +94.1% | 0.65 | 1.72 | +166.5% | 0.000 |
| `grasp_zoom_xattn` vs `zoom_xattn` | sort shape | position (cm) | 198 | 0.48 | 0.37 | -22.2% | 0.15 | 0.17 | +11.8% | 0.661 |
| `grasp_zoom_xattn` vs `zoom_xattn` | sort shape | rotation (°) | 198 | 18.74 | 19.13 | +2.1% | 2.38 | 3.00 | +26.0% | 0.868 |
| `grasp_zoom_xattn` vs `zoom_xattn` | sort shape | grasp yaw abs (°) | 34 | 2.24 | 3.07 | +37.3% | 1.80 | 2.19 | +21.7% | 0.101 |
| `grasp_zoom_xattn` vs `zoom_xattn` | slide block | position (cm) | 122 | 0.24 | 0.21 | -12.2% | 0.19 | 0.18 | -6.6% | 0.207 |
| `grasp_zoom_xattn` vs `zoom_xattn` | slide block | rotation (°) | 122 | 0.97 | 1.08 | +11.7% | 0.71 | 0.78 | +10.0% | 0.272 |
| `grasp_zoom_xattn` vs `both_lr1e5` | insert peg | position (cm) | 200 | 0.20 | 0.17 | -11.0% | 0.10 | 0.10 | +0.0% | 0.000 |
| `grasp_zoom_xattn` vs `both_lr1e5` | insert peg | rotation (°) | 200 | 20.34 | 23.37 | +14.9% | 1.93 | 2.85 | +47.3% | 0.004 |
| `grasp_zoom_xattn` vs `both_lr1e5` | insert peg | grasp yaw abs (°) | 40 | 1.31 | 2.27 | +73.3% | 0.90 | 1.72 | +91.3% | 0.008 |
| `grasp_zoom_xattn` vs `both_lr1e5` | sort shape | position (cm) | 198 | 0.40 | 0.37 | -7.0% | 0.18 | 0.17 | -8.8% | 0.010 |
| `grasp_zoom_xattn` vs `both_lr1e5` | sort shape | rotation (°) | 198 | 18.77 | 19.13 | +1.9% | 2.71 | 3.00 | +10.4% | 0.114 |
| `grasp_zoom_xattn` vs `both_lr1e5` | sort shape | grasp yaw abs (°) | 34 | 1.85 | 3.07 | +66.6% | 1.55 | 2.19 | +40.8% | 0.005 |
| `grasp_zoom_xattn` vs `both_lr1e5` | slide block | position (cm) | 122 | 0.25 | 0.21 | -13.9% | 0.20 | 0.18 | -8.3% | 0.066 |
| `grasp_zoom_xattn` vs `both_lr1e5` | slide block | rotation (°) | 122 | 0.95 | 1.08 | +13.5% | 0.74 | 0.78 | +5.4% | 0.048 |
| `zoom_xattn` vs `baseline_lr1e5` | insert peg | position (cm) | 200 | 0.36 | 0.19 | -48.4% | 0.09 | 0.11 | +18.6% | 0.057 |
| `zoom_xattn` vs `baseline_lr1e5` | insert peg | rotation (°) | 200 | 19.45 | 21.60 | +11.1% | 1.31 | 1.83 | +39.4% | 0.005 |
| `zoom_xattn` vs `baseline_lr1e5` | insert peg | grasp yaw abs (°) | 40 | 0.84 | 1.17 | +38.5% | 0.71 | 0.65 | -8.6% | 0.340 |
| `zoom_xattn` vs `baseline_lr1e5` | sort shape | position (cm) | 198 | 0.38 | 0.48 | +27.1% | 0.14 | 0.15 | +2.3% | 0.382 |
| `zoom_xattn` vs `baseline_lr1e5` | sort shape | rotation (°) | 198 | 18.77 | 18.74 | -0.2% | 1.71 | 2.38 | +39.3% | 0.003 |
| `zoom_xattn` vs `baseline_lr1e5` | sort shape | grasp yaw abs (°) | 34 | 0.97 | 2.24 | +130.1% | 0.96 | 1.80 | +86.7% | 0.001 |
| `zoom_xattn` vs `baseline_lr1e5` | slide block | position (cm) | 122 | 0.17 | 0.24 | +41.8% | 0.14 | 0.19 | +42.0% | 0.000 |
| `zoom_xattn` vs `baseline_lr1e5` | slide block | rotation (°) | 122 | 0.89 | 0.97 | +8.9% | 0.75 | 0.71 | -5.1% | 0.356 |
| `grasp_zoom_xattn` vs `baseline_lr1e5` | insert peg | position (cm) | 200 | 0.36 | 0.17 | -51.6% | 0.09 | 0.10 | +14.6% | 0.743 |
| `grasp_zoom_xattn` vs `baseline_lr1e5` | insert peg | rotation (°) | 200 | 19.45 | 23.37 | +20.1% | 1.31 | 2.85 | +117.4% | 0.000 |
| `grasp_zoom_xattn` vs `baseline_lr1e5` | insert peg | grasp yaw abs (°) | 40 | 0.84 | 2.27 | +168.8% | 0.71 | 1.72 | +143.5% | 0.000 |
| `grasp_zoom_xattn` vs `baseline_lr1e5` | sort shape | position (cm) | 198 | 0.38 | 0.37 | -1.1% | 0.14 | 0.17 | +14.4% | 0.010 |
| `grasp_zoom_xattn` vs `baseline_lr1e5` | sort shape | rotation (°) | 198 | 18.77 | 19.13 | +1.9% | 1.71 | 3.00 | +75.5% | 0.002 |
| `grasp_zoom_xattn` vs `baseline_lr1e5` | sort shape | grasp yaw abs (°) | 34 | 0.97 | 3.07 | +215.9% | 0.96 | 2.19 | +127.1% | 0.000 |
| `grasp_zoom_xattn` vs `baseline_lr1e5` | slide block | position (cm) | 122 | 0.17 | 0.21 | +24.4% | 0.14 | 0.18 | +32.7% | 0.000 |
| `grasp_zoom_xattn` vs `baseline_lr1e5` | slide block | rotation (°) | 122 | 0.89 | 1.08 | +21.7% | 0.75 | 0.78 | +4.3% | 0.040 |
