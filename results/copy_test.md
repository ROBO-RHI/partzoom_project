# Copying test (raw script output)

**`align` is an oracle, privileged condition** (it reads the true object pose to rotate the pre-grasp).

`python partzoom/copy_summary.py`

## A. Offline: response of the predicted yaw to a yaw perturbation of the gripper-history input (images unchanged), `baseline_lr1e5`, val demos

Slope = predicted yaw change / history yaw change, median over episodes x seeds x deltas (±5, ±10, ±20°) [interquartile range]. 1 = follows the proprioceptive yaw, 0 = ignores it.

### insert_onto_square_peg (20 val demos)

| history entries rotated | kf0 | kf1 | kf2 | kf3 | kf4 |
|---|---|---|---|---|---|
| all | 0.00 [-0.00, 0.00] | 0.00 [-0.00, 0.00] | 0.00 [-0.00, 0.00] | 0.00 [-0.00, 0.00] | 0.00 [-0.00, 0.00] |
| current | 0.00 [-0.00, 0.00] | 0.00 [-0.00, 0.00] | 0.00 [-0.00, 0.00] | 0.00 [-0.00, 0.00] | 0.00 [-0.00, 0.00] |

| kf | δ = -20°: mean response (deg) | δ = -10°: mean response (deg) | δ = -5°: mean response (deg) | δ = +5°: mean response (deg) | δ = +10°: mean response (deg) | δ = +20°: mean response (deg) |
|---|---|---|---|---|---|---|
| kf0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| kf1 | -0.0 | -0.0 | -0.0 | -0.0 | -0.0 | -0.0 |
| kf2 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| kf3 | -0.0 | -0.0 | -0.0 | -0.0 | -0.0 | -0.0 |
| kf4 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |

Position change for ±10°: median 0.0 mm; gripper open/close prediction flipped in 0.0% of cases.

### place_shape_in_shape_sorter (20 val demos)

| history entries rotated | kf0 | kf1 | kf2 | kf3 | kf4 |
|---|---|---|---|---|---|
| all | 0.00 [-0.00, 0.00] | 0.00 [-0.00, 0.00] | 0.00 [-0.00, 0.00] | 0.00 [-0.00, 0.00] | 0.00 [-0.00, 0.00] |
| current | 0.00 [-0.00, 0.00] | 0.00 [-0.00, 0.00] | 0.00 [-0.00, 0.00] | 0.00 [-0.00, 0.00] | 0.00 [-0.00, 0.00] |

| kf | δ = -20°: mean response (deg) | δ = -10°: mean response (deg) | δ = -5°: mean response (deg) | δ = +5°: mean response (deg) | δ = +10°: mean response (deg) | δ = +20°: mean response (deg) |
|---|---|---|---|---|---|---|
| kf0 | -0.0 | -0.0 | -0.0 | -0.0 | -0.0 | -0.0 |
| kf1 | -0.0 | -0.0 | -0.0 | -0.0 | -0.0 | -0.0 |
| kf2 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| kf3 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| kf4 | -0.0 | -0.0 | -0.0 | -0.0 | -0.0 | -0.0 |

Position change for ±10°: median 0.0 mm; gripper open/close prediction flipped in 0.0% of cases.

## B. Closed loop: the executed pre-grasp is rotated by δ; does the grasp keep the rotation?

`baseline_lr1e5`, test scenes 0–99. Grasp aim = object yaw in the gripper frame before the fingers close, relative to the expert grasp, modulo the object's symmetry. Slope = (aim(δ) − aim(0)) / (−δ): 1 = the grasp copies the pre-grasp yaw, 0 = it re-estimates the yaw from the object. Cylinder excluded (continuous symmetry).

| task | δ | n | slope median [IQR] | |grasp cmd − current gripper yaw| median (deg) | grasp aim |yaw| median (deg) |
|---|---|---|---|---|---|
| insert_onto_square_peg | 0 | 100 | – | 1.0 | 5.8 |
| insert_onto_square_peg | +10° | 100 | 1.00 [0.91, 1.12] | 0.8 | 10.2 |
| insert_onto_square_peg | −10° | 100 | 1.03 [0.91, 1.14] | 0.8 | 11.0 |
| insert_onto_square_peg | align (**privileged**) | 100 | – | 0.7 | 0.7 |
| place_shape_in_shape_sorter | 0 | 83 | – | 0.9 | 18.9 |
| place_shape_in_shape_sorter | +10° | 82 | 0.91 [0.72, 1.07] | 1.2 | 18.8 |
| place_shape_in_shape_sorter | −10° | 83 | 0.99 [0.81, 1.11] | 0.8 | 26.1 |
| place_shape_in_shape_sorter | align (**privileged**) | 83 | – | 0.9 | 0.9 |

### Success with the pre-grasp aligned to the object (privileged), full episodes

| task | `none` (comp_eval, same harness) | pre-grasp `align` (**privileged**) | Δ (wins/losses, McNemar p) | release correction (IC.2, **privileged**) |
|---|---|---|---|---|
| insert_onto_square_peg | 57/100 | 81/100 (72–87) | +24 (30/6, 7e-05) | 80/100 |
| place_shape_in_shape_sorter | 41/100 | 52/100 (42–62) | +11 (19/8, 0.052) | 54/100 |
| – cube | 4/21 | 7/21 | | 9/21 |
| – cylinder | 12/17 | 10/17 | | 14/17 |
| – moon | 13/20 | 19/20 | | 16/20 |
| – star | 10/19 | 9/19 | | 15/19 |
| – triangular_prism | 2/23 | 7/23 | | 0/23 |
