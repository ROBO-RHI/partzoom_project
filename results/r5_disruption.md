# Starting disruption on the released checkpoint (no training)

Position and rotation errors over all val keyframes; grasp yaw over grasp keyframes (predicted vs demo grasp, modulo symmetry; cylinder excluded). Aligned = |err| ≤ P/8. Normalised = |err|/(P/2), 0.5 for a random yaw.

## Per model

| model | task | keyframes | pos mean / median (cm) | rot mean / median (°) | grasps (yaw-defined) | grasp yaw mean / median abs (°) | aligned | normalised [95% CI] |
|---|---|---|---|---|---|---|---|---|
| `zoom` | insert peg | 200 | 0.38 / 0.11 | 25.53 / 2.14 | 40 | 1.1 / 0.7 | 40/40 (100%) | 0.025 [0.019, 0.033] |
| `zoom` | sort shape | 198 | 0.56 / 0.19 | 16.44 / 2.31 | 34 | 1.9 / 1.6 | 34/34 (100%) | 0.062 [0.047, 0.078] |
| `zoom_xattn` | insert peg | 200 | 0.37 / 0.11 | 25.49 / 2.10 | 40 | 1.1 / 0.8 | 40/40 (100%) | 0.025 [0.018, 0.032] |
| `zoom_xattn` | sort shape | 198 | 0.57 / 0.17 | 16.41 / 2.29 | 34 | 1.8 / 1.6 | 34/34 (100%) | 0.062 [0.047, 0.078] |
| `phase` | insert peg | 200 | 0.38 / 0.12 | 29.51 / 5.29 | 40 | 5.0 / 3.6 | 36/40 (90%) | 0.111 [0.083, 0.141] |
| `phase` | sort shape | 198 | 0.55 / 0.17 | 22.67 / 4.90 | 34 | 6.6 / 3.2 | 28/34 (82%) | 0.151 [0.096, 0.212] |
| `phase_xattn` | insert peg | 200 | 0.38 / 0.12 | 29.51 / 5.23 | 40 | 5.1 / 3.6 | 35/40 (88%) | 0.112 [0.084, 0.143] |
| `phase_xattn` | sort shape | 198 | 0.55 / 0.17 | 22.64 / 4.86 | 34 | 6.6 / 3.2 | 28/34 (82%) | 0.151 [0.096, 0.212] |

## Paired changes (new vs ref, identical inputs)

Δ% = (mean_new − mean_ref) / mean_ref. Wilcoxon signed-rank on per-prediction errors. ⚠ marks a mean increase above 20% (decision rule).

| new vs ref | task | metric | n | ref mean | new mean | Δ% mean | ref median | new median | Δ% median | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|---|---|
| `zoom_xattn` vs `zoom` | insert peg | position (cm) | 200 | 0.38 | 0.37 | -1.4% | 0.11 | 0.11 | -6.3% | 0.001 |
| `zoom_xattn` vs `zoom` | insert peg | rotation (°) | 200 | 25.53 | 25.49 | -0.1% | 2.14 | 2.10 | -1.9% | 0.458 |
| `zoom_xattn` vs `zoom` | insert peg | grasp yaw abs (°) | 40 | 1.14 | 1.12 | -2.2% | 0.72 | 0.77 | +5.7% | 0.237 |
| `zoom_xattn` vs `zoom` | sort shape | position (cm) | 198 | 0.56 | 0.57 | +0.4% | 0.19 | 0.17 | -6.8% | 0.227 |
| `zoom_xattn` vs `zoom` | sort shape | rotation (°) | 198 | 16.44 | 16.41 | -0.2% | 2.31 | 2.29 | -0.8% | 0.723 |
| `zoom_xattn` vs `zoom` | sort shape | grasp yaw abs (°) | 34 | 1.85 | 1.85 | -0.2% | 1.63 | 1.57 | -4.1% | 0.761 |
| `phase_xattn` vs `phase` | insert peg | position (cm) | 200 | 0.38 | 0.38 | -1.6% | 0.12 | 0.12 | -2.8% | 0.000 |
| `phase_xattn` vs `phase` | insert peg | rotation (°) | 200 | 29.51 | 29.51 | -0.0% | 5.29 | 5.23 | -1.1% | 0.379 |
| `phase_xattn` vs `phase` | insert peg | grasp yaw abs (°) | 40 | 4.99 | 5.05 | +1.2% | 3.57 | 3.58 | +0.1% | 0.048 |
| `phase_xattn` vs `phase` | sort shape | position (cm) | 198 | 0.55 | 0.55 | +0.1% | 0.17 | 0.17 | +0.4% | 0.708 |
| `phase_xattn` vs `phase` | sort shape | rotation (°) | 198 | 22.67 | 22.64 | -0.1% | 4.90 | 4.86 | -0.8% | 0.587 |
| `phase_xattn` vs `phase` | sort shape | grasp yaw abs (°) | 34 | 6.59 | 6.60 | +0.1% | 3.18 | 3.22 | +1.1% | 0.661 |

**Decision rule not triggered:** no paired mean increase above 20%.
