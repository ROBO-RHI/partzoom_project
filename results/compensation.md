# In-hand compensation and grasp-yaw tables (raw script output)

**`release` and `carry` are oracle, privileged conditions** (they read the true in-hand object pose from the simulator).

`python partzoom/comp_summary.py insert_onto_square_peg`

## insert_onto_square_peg: 100 paired scenes

| condition | privileged? | success | 95% CI | vs `none`: Δ (w/l, McNemar p) | planner errors | mean corrections/episode | median |yaw correction| (deg) |
|---|---|---|---|---|---|---|---|
| logged evaluation (`baseline_lr1e5`, eval_rollouts.py) | no | 59/100 | 49–68 | +2 (12/10, 0.83) | | | |
| `none` | no | 57/100 | 47–66 | – | 0 | 0.00 | 0.0 |
| `release` | **yes** | 80/100 | 71–87 | +23 (27/4, 3.4e-05) | 0 | 1.00 | 6.2 |
| `carry` | **yes** | 64/100 | 54–73 | +7 (20/13, 0.3) | 0 | 2.99 | 6.5 |

| condition | episodes with a release | arm stalls > 5 mm above commanded release pose | success when stalled | success when not stalled |
|---|---|---|---|---|
| `none` | 100 | 21 | 3/21 | 54/79 |
| `release` | 100 | 5 | 0/5 | 80/95 |
| `carry` | 100 | 15 | 2/15 | 62/85 |

### Where the in-hand yaw comes from (`none`, 100 episodes with a held grasp and a release)

Signed yaw of the object about the gripper axis relative to the expert grasp (mod symmetry), decomposed as aim (before the fingers close) + change while closing + change during the carry = yaw at release.

| component | median |value| (deg) | 90th pct |value| | share of variance of the release yaw |
|---|---|---|---|
| grasp aim (gripper vs object before closing) | 6.7 | 21.4 | 1.13 |
| change while the fingers close | 0.3 | 0.6 | 0.00 |
| change during the carry | 0.3 | 1.7 | 0.01 |
| total, at release | 6.5 | 19.7 | 1.00 |

Spearman(aim, release yaw) = 1.00
Planar offset from the expert grasp: before closing median 1.2 mm, at release 1.2 mm

| |grasp aim yaw| (control) | n | success `none` | success `release` | success `carry` |
|---|---|---|---|---|
| 0–3° | 24 | 18 | 18 | 18 |
| 3–6° | 21 | 17 | 19 | 19 |
| 6–10° | 17 | 10 | 13 | 13 |
| 10–20° | 24 | 10 | 19 | 11 |
| 20–180° | 14 | 2 | 11 | 3 |

`python partzoom/comp_summary.py place_shape_in_shape_sorter`

## place_shape_in_shape_sorter: 100 paired scenes

| condition | privileged? | success | 95% CI | vs `none`: Δ (w/l, McNemar p) | planner errors | mean corrections/episode | median |yaw correction| (deg) |
|---|---|---|---|---|---|---|---|
| logged evaluation (`baseline_lr1e5`, eval_rollouts.py) | no | 38/100 | 29–48 | -3 (9/12, 0.66) | | | |
| `none` | no | 41/100 | 32–51 | – | 0 | 0.00 | 0.0 |
| `release` | **yes** | 54/100 | 44–63 | +13 (17/4, 0.0072) | 0 | 0.95 | 14.9 |
| `carry` | **yes** | 40/100 | 31–50 | -1 (9/10, 1) | 0 | 2.75 | 11.9 |

| condition | episodes with a release | arm stalls > 5 mm above commanded release pose | success when stalled | success when not stalled |
|---|---|---|---|---|
| `none` | 99 | 49 | 7/49 | 34/50 |
| `release` | 100 | 45 | 8/45 | 46/55 |
| `carry` | 100 | 47 | 6/47 | 34/53 |

### Where the in-hand yaw comes from (`none`, 96 episodes with a held grasp and a release)

Signed yaw of the object about the gripper axis relative to the expert grasp (mod symmetry), decomposed as aim (before the fingers close) + change while closing + change during the carry = yaw at release.

| component | median |value| (deg) | 90th pct |value| | share of variance of the release yaw |
|---|---|---|---|
| grasp aim (gripper vs object before closing) | 13.9 | 63.0 | 0.97 |
| change while the fingers close | 0.0 | 0.3 | 0.00 |
| change during the carry | 0.1 | 1.8 | 0.05 |
| total, at release | 13.9 | 62.2 | 1.00 |

Spearman(aim, release yaw) = 0.96
Planar offset from the expert grasp: before closing median 4.3 mm, at release 4.2 mm

| |grasp aim yaw| (control) | n | success `none` | success `release` | success `carry` |
|---|---|---|---|---|
| 0–3° | 24 | 15 | 17 | 16 |
| 3–6° | 3 | 2 | 2 | 2 |
| 6–10° | 13 | 6 | 7 | 3 |
| 10–20° | 15 | 6 | 8 | 7 |
| 20–180° | 41 | 12 | 19 | 11 |

| object | condition | n | success | stalled > 5 mm (success) | median stall (mm) | object–drop point xy at release, median mm: success / fail |
|---|---|---|---|---|---|---|
| cube | `none` | 21 | 4 | 18 (2) | 13.2 | 1.1 / 6.2 |
| cube | `release` | 21 | 9 | 16 (5) | 13.0 | 1.1 / 6.9 |
| cube | `carry` | 21 | 5 | 18 (3) | 13.6 | 1.2 / 2.6 |
| cylinder | `none` | 17 | 12 | 5 (3) | 0.0 | 2.2 / 171.3 |
| cylinder | `release` | 17 | 14 | 3 (3) | -0.1 | 2.4 / 172.0 |
| cylinder | `carry` | 17 | 14 | 3 (3) | 0.0 | 2.5 / 173.7 |
| moon | `none` | 20 | 13 | 2 (0) | 0.4 | 5.1 / 261.6 |
| moon | `release` | 20 | 16 | 2 (0) | -0.1 | 4.1 / 309.9 |
| moon | `carry` | 20 | 15 | 1 (0) | -0.2 | 8.2 / 276.2 |
| star | `none` | 19 | 10 | 3 (1) | 1.2 | 7.5 / 22.9 |
| star | `release` | 19 | 15 | 1 (0) | -0.0 | 4.3 / 273.4 |
| star | `carry` | 19 | 6 | 2 (0) | 0.7 | 6.4 / 22.9 |
| triangular_prism | `none` | 23 | 2 | 21 (1) | 12.7 | 9.8 / 7.4 |
| triangular_prism | `release` | 23 | 0 | 23 (0) | 12.6 | – / 12.5 |
| triangular_prism | `carry` | 23 | 0 | 23 (0) | 12.7 | – / 21.7 |

`python partzoom/trace_summary.py insert_onto_square_peg`

## insert_onto_square_peg: 100 scenes (cylinder excluded: continuous symmetry)

| object | n grasped | commanded grasp |yaw| median [p90] | commanded pre-grasp |yaw| median | |grasp − pre-grasp| median | object rotation before the fingers close, median (max) | tip vs command median |
|---|---|---|---|---|---|---|
| all | 100 | 6.9 [21.0] | 7.0 | 0.9 | 0.00 (0.00) | 0.02 |

`python partzoom/trace_summary.py place_shape_in_shape_sorter`

## place_shape_in_shape_sorter: 100 scenes (cylinder excluded: continuous symmetry)

| object | n grasped | commanded grasp |yaw| median [p90] | commanded pre-grasp |yaw| median | |grasp − pre-grasp| median | object rotation before the fingers close, median (max) | tip vs command median |
|---|---|---|---|---|---|---|
| all | 83 | 21.5 [64.1] | 22.4 | 0.7 | 0.00 (6.97) | 0.01 |
| cube | 21 | 7.8 [10.1] | 7.5 | 0.4 | 0.00 (0.00) | 0.01 |
| moon | 20 | 53.7 [161.0] | 53.2 | 0.8 | 0.00 (6.01) | 0.01 |
| star | 19 | 24.1 [31.8] | 23.5 | 0.7 | 0.00 (6.97) | 0.01 |
| triangular_prism | 23 | 36.0 [49.6] | 36.1 | 1.1 | 0.00 (0.00) | 0.01 |

`python partzoom/offline_kf_yaw.py`

## insert_onto_square_peg: median |yaw error| of the predicted gripper pose (deg), 90th pct in brackets

| model | kf0 | kf1 | kf2 | kf3 | kf4 |
|---|---|---|---|---|---|
| `released` | 7.2 [30.3] | 0.6 [1.5] | 0.9 [1.9] | 4.2 [10.0] | 0.9 [1.5] |
| `baseline_lr1e5` | 7.0 [26.1] | 0.7 [1.5] | 0.9 [1.9] | 3.4 [12.8] | 0.6 [1.6] |
| `both_lr1e5` | 7.5 [22.7] | 0.9 [2.5] | 1.3 [2.4] | 3.6 [15.5] | 1.0 [2.8] |
| `c2f_lr1e5` | 9.7 [26.2] | 0.6 [1.5] | 0.7 [1.5] | 2.9 [10.7] | 0.6 [2.2] |

Demos: ground-truth yaw change pre-grasp (kf0) -> grasp (kf1): median 0.08, max 0.25 deg (n=20)

## place_shape_in_shape_sorter: median |yaw error| of the predicted gripper pose (deg), 90th pct in brackets

| model | kf0 | kf1 | kf2 | kf3 |
|---|---|---|---|---|
| `released` | 11.3 [19.3] | 0.7 [2.0] | 0.7 [1.6] | 5.3 [18.6] |
| `baseline_lr1e5` | 10.9 [15.6] | 1.0 [1.8] | 0.9 [2.1] | 8.2 [16.0] |
| `both_lr1e5` | 13.9 [28.9] | 1.6 [3.8] | 1.3 [3.7] | 5.7 [14.5] |
| `c2f_lr1e5` | 12.9 [38.1] | 1.0 [2.2] | 0.9 [1.9] | 7.0 [16.6] |

Demos: ground-truth yaw change pre-grasp (kf0) -> grasp (kf1): median 0.05, max 0.30 deg (n=17)
