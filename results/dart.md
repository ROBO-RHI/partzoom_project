## 1. Closed-loop success, 100 test scenes per task (episodes 0–99)

| task | `baseline_lr1e5` | `dart_lr1e5` | Δ (wins/losses, McNemar p) |
|---|---|---|---|
| insert_onto_square_peg | 59/100 [49–68] | 57/100 [47–66] | -2 (16/18, 0.86) |
| place_shape_in_shape_sorter | 38/100 [29–48] | 40/100 [31–50] | +2 (14/12, 0.85) |
| slide_block_to_color_target | 97/100 [92–99] | 97/100 [92–99] | +0 (3/3, 1) |
| **pooled** | 194/300 | 194/300 | +0.0 (33/33, 1) |

## 2. Closed-loop grasp yaw error (object yaw in the gripper before the fingers close, vs the expert grasp)

Same scenes, copying-test runs with δ = 0 (stop after the grasp). Cylinder excluded.

| task | n | `baseline_lr1e5` median abs. (°) [p90] | `dart_lr1e5` median abs. (°) [p90] | share of scenes < 5°: baseline / DART | paired Wilcoxon p |
|---|---|---|---|---|---|
| insert_onto_square_peg | 100 | 5.8 [20.8] | 8.1 [22.7] | 47% / 37% | 0.083 |
| place_shape_in_shape_sorter | 83 | 18.9 [81.4] | 19.4 [97.4] | 13% / 14% | 0.71 |
| – cube | 21 | 8.0 | 11.1 | 24% / 14% | |
| – moon | 20 | 54.2 | 79.7 | 10% / 15% | |
| – star | 19 | 21.3 | 15.4 | 11% / 16% | |
| – triangular_prism | 23 | 33.7 | 33.1 | 9% / 13% | |

## 3. Copying test: share of a ±10° pre-grasp rotation kept by the grasp (median slope [IQR])

| task | δ | `baseline_lr1e5` | `dart_lr1e5` |
|---|---|---|---|
| insert_onto_square_peg | +10° | 1.00 [0.91, 1.12] | 1.05 [0.91, 1.14] |
| insert_onto_square_peg | −10° | 1.03 [0.91, 1.14] | 1.01 [0.89, 1.12] |
| place_shape_in_shape_sorter | +10° | 0.91 [0.72, 1.07] | 0.97 [0.85, 1.13] |
| place_shape_in_shape_sorter | −10° | 0.99 [0.81, 1.11] | 0.94 [0.78, 1.09] |

## 4. Probe: rotated pre-grasp views, single prediction (no closed loop)

follow = predicted grasp yaw error (vs the demo's true grasp) / rotation δ. 1 = keeps the rotated yaw (copy), 0 = predicts the true grasp. 'rotates back' = share of views with follow < 0.5. Control = unrotated demo frame.

| task | views | model | n | follow median [IQR] | rotates back (follow < 0.5) | control: abs. yaw error on demo frame, median (°) |
|---|---|---|---|---|---|---|
| insert_onto_square_peg | DART training views | `baseline_lr1e5` | 400 | 1.01 [0.94, 1.07] | 0% | 0.64 |
| insert_onto_square_peg | DART training views | `dart_lr1e5` | 400 | 1.01 [0.93, 1.08] | 1% | 1.06 |
| insert_onto_square_peg | held-out val views | `baseline_lr1e5` | 80 | 0.97 [0.92, 1.04] | 0% | 0.63 |
| insert_onto_square_peg | held-out val views | `dart_lr1e5` | 80 | 0.98 [0.88, 1.06] | 0% | 0.85 |
| place_shape_in_shape_sorter | DART training views | `baseline_lr1e5` | 306 | 1.00 [0.94, 1.06] | 0% | 0.78 |
| place_shape_in_shape_sorter | DART training views | `dart_lr1e5` | 306 | 0.99 [0.90, 1.07] | 0% | 1.00 |
| place_shape_in_shape_sorter | held-out val views | `baseline_lr1e5` | 68 | 0.99 [0.93, 1.04] | 1% | 0.64 |
| place_shape_in_shape_sorter | held-out val views | `dart_lr1e5` | 68 | 0.99 [0.87, 1.08] | 3% | 1.03 |
