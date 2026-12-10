# Ablations and negative results: index

Every experiment in the final report (*Read and Compensate: Fixing Orientation Errors in 3D Diffuser Actor*, Group 24, 16-831 Fall 2026), with its result and the file holding the per-scene data and tests. Policy: `baseline_lr1e5` unless stated. Closed loop: 100 test scenes per task (episodes 0–99), exact McNemar vs a same-session control, paired by scene. Harsh's zoom, c2f and DART results are on branch `exp/final-presentation` (now in `main`), in `final/RESULTS.md`.

## 1. Final method (Read & Compensate)

| task | control | Read & Compensate | test | oracle ceiling | file |
|---|---|---|---|---|---|
| insert peg (1 session) | 63 | 79 | p = 0.005 | 75 | `results/read_compensate/report.md` |
| sort shape (2 sessions pooled) | 83/200 | 102/200 | McNemar p = 0.0054; scene-level sign test 22/9, p = 0.029 | 54 (1 session) | `results/read_compensate/replication.md` |

Sort by shape, pooled: cube 10 → 21 (sign test p = 0.02), prism 2 → 11 (p = 0.03), both up in both sessions; untouched shapes within noise (cylinder 20 → 24, star 17 → 14, moon 34 → 32). Same arm on the same scenes repeats its outcome on 87/100 (control) and 82/100 (method) scenes.

## 2. Method ablations (added one at a time, each vs its own same-session control)

| step | what changes | insert peg | sort shape | file |
|---|---|---|---|---|
| (a) | approach probe | 63 → 78 (p = 0.017) | 41 → 44 (p = 0.66) | `results/read_compensate/report.md` |
| (b) | (a) + in-hand probe, release compensated | 63 → 79 (p = 0.005) | 41 → 40 (p = 1.0) | same |
| (c) | oracle: true approach yaw + true grip | 75 | 54 (p = 0.019) | same |
| (d) | (b) with shape gating (star, moon uncorrected; cube approach only) | – | 44 vs 44 (p = 1.0) | `results/read_compensate/shape_aware.md` |
| (e) | (d) + contact search (cube, prism) | – | 42 → 45 (p = 0.66) | `results/read_compensate/contact_search.md` |
| (f) | (e) + approach probes refit on 250 extra reset-generated scenes per shape | – | 38 → 53 (p = 0.003); replication 45 → 49 (p = 0.50) | `results/read_compensate/approach_refit.md`, `replication.md` |

Notes:
- Grip compensation fixes the prism's release angle ((b): release yaw in tolerance 2/23 → 14/23) but not success, until the approach is also accurate.
- Prism position is not the limit: in (c), prism successes and failures have the same release xy error (9.7 vs 8.5 mm, p = 0.79) but release yaw 0.6° vs 7.5°.
- Contact search succeeds every time it finds the slot (prism 5/5, cube 4/4 in (f)), and finds it only when the yaw is already within tolerance.
- Refit: held-out approach error, cube 3.1° → 2.3°, prism 16.9° → 8.8°. The pre-set gate (prism < 8°) narrowly failed (8.8°); (f) was run anyway because the error halved, and then replicated in a second session.
- **Not run:** leave-one-out ablations of (f) (for example (f) without contact search or without grip compensation); gating with the refit probes; a second session for the final insert result and for the sort oracle.

## 3. Readout and features (offline)

| comparison | result | file |
|---|---|---|
| Approach yaw from the first frame: policy output vs linear probe | insert 10.4° vs 3.4°; sort 12.0° vs 9.7° | `results/diag_approach_yaw.md`, `results/diag_probe_yaw.md` |
| Probe features | CLIP coarse 3.4°, CLIP zoom 3.6°, SAM2 zoom 2.5° (insert); differences not significant | `results/diag_probe_yaw.md` |
| Readout type (sort, 50 held-out scenes) | ridge vs 1-layer MLP vs 2-layer MLP vs attention pooling: prism 8.6° / 10.1° / 8.8° / 7.5°; cube 2.3° / 2.7° / 2.5° / 2.2°; no difference significant | `results/read_compensate/readout_offline.md` |
| Probe training data | prism ridge: 25% of scenes 11.1°, 50% 10.0°, 100% 8.6° | same |

## 4. Where the tokens come from (insert peg, approach probe)

| pooling region | success | file |
|---|---|---|
| true object box | 78 | `results/r6_probe_robust.md` |
| box shifted σ = 1 cm / 2 cm | 80 / 78 | same |
| no box: tokens within 12 cm of the policy's predicted approach | 76 | same |
| all 4,096 tokens | 54 (control 56) | same |
| second training seed, own probe | 80 (its control 54) | same |

## 5. Diagnosis

| finding | numbers | file |
|---|---|---|
| Grasp yaw decides insert peg | success 63% when aligned vs 19% misaligned (p < 0.001), every model | `results/grasp_yaw.md` |
| Oracle yaw | closing step 56 → 75 (insert), 46 → 50 (sort); approach 80 / 53 | `results/diag_oracle_yaw.md` |
| Grasp copies the hover | copy slope 0.99 [0.97, 1.00] | `results/r6_copy_slope.md` |
| Start vs drift | failures wrong from the start 25/44 (insert), 36/54 (sort); drift 15 / 10; none recovers | `results/diag2/start_vs_drift.md` |
| Sort failure taxonomy | cube and prism fail on angle and position together, star on position | `results/diag2/sort_taxonomy.md` |
| Symmetric label ambiguity | identical-looking scenes get labels in different modes: ring 50%, cube 49%, prism 66%, star 69% | `results/diag2/label_symmetry.md` |

## 6. Negative results

| idea | result | file |
|---|---|---|
| Zoom variants (lr 1e-5) | insert / sort: baseline 52 / 46, PartZoom 46 / 40, zoom cross-attention 52 / 46, grasp-only zoom 51 / 44 (grasp yaw significantly worse) | `results/r5_closed_loop.md` |
| Zoom with the approach yaw corrected (privileged) | c2f 81 = baseline 81; part + zoom 66 (p = 0.006) | `final/RESULTS.md` on `main` |
| Canonical symmetric labels (2 seeds pooled) | insert 100/200 vs 115/200 (p = 0.12); sort 69/200 vs 84/200 (p = 0.053); moon worse 22/40 vs 31/40 (p = 0.035) | `results/r7_canon.md` |
| De-copying with wrong-yaw hovers (2 seeds) | copy slope 0.98–1.00; −1.0 insert, −1.5 sort (p ≥ 0.74) | `results/r6_copy_slope_train.md`, `results/r6_closed_loop.md` |
| DART-style pre-grasp views (Harsh) | short run ties (194 vs 194/300); 8,000 steps: copying preference 1.01 → 0.23, demo-frame yaw error 0.8° → 9.0°, closed loop −12 points pooled (p = 0.008) | `results/dart.md` and `final/RESULTS.md`, both on `main` |
| Nonlinear readouts | no better than ridge (section 3) | `results/read_compensate/readout_offline.md` |
