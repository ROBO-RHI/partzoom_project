# PartZoom: results summary (Group 24, 16-831 Fall 2026)

Harshvardhan Aditya · Raghav Mehta · Ishita Srivastava

This is the short version: the most informative experiments, in the order we ran them. Every number comes from the full write-up, [../RESULTS.md](../RESULTS.md), which has all runs, per-episode data, statistics and commands. The slides are [Group24_PartZoom.pptx](Group24_PartZoom.pptx) (PDF: [Group24_PartZoom.pdf](Group24_PartZoom.pdf)).

Anything that uses **privileged simulator information** (oracle part boxes, true object poses) is marked **(privileged)**.

## Setup

- **Policy:** 3D Diffuser Actor (3DDA; Ke et al., 2024), released 18-task PerAct checkpoint. Its trajectory tokens attend to 819 of the 4096 scene tokens, chosen by farthest-point sampling (FPS).
- **Tasks:** three RLBench precision tasks: insert peg (square ring onto a spoke), sort shape (shape into its hole) and slide block.
- **Evaluation:** closed-loop success on fixed held-out test scenes, either 50 or 100 per task (same seeds for every model), compared with paired exact McNemar tests. Offline errors use 20 held-out demos per task × 2 seeds.
- **Released checkpoint on 100 scenes:** insert peg 51%, sort shape 40%, slide block 98% (pooled 63%, 189/300).

## 1. Our method: put the token budget on the part

| variant | what changes (same 819-token budget) |
|---|---|
| part-aware sampling | coarse tokens inside the part regions first (up to 50% of the budget), FPS for the rest **(privileged regions)** |
| part zoom | 563 FPS tokens + 256 fine tokens re-encoded from 128 × 128 RGB-D crops around each part **(privileged regions)** |
| part sampling + zoom | both of the above |
| coarse-to-fine (c2f), no oracle | crops around the gripper and the model's own first-pass target, read through a zero-initialised gated cross-attention |

**Where the tokens go** (260 held-out keyframes, 3 tasks):

| | upstream FPS | part-aware sampling | part sampling + zoom |
|---|---|---|---|
| share of the 819 tokens inside the part regions | 11% | 23% | **51%** (4.7×) |
| share within 5 cm of the end effector | 10% | 16% | 20% |

## 2. Zoom halves the insertion error (offline)

Position error on insert-peg insertion keyframes (cm, lower is better). Each pair has the same data, recipe and budget.

| learning rate | FPS baseline | part sampling + zoom | change |
|---|---|---|---|
| 1e-4 | 0.63 | **0.23** | −63% |
| 2e-5 | 0.74 | **0.27** | −64% |
| 1e-5 | 0.54 | **0.27** | −50% |

Pooled over the three tasks, the change at lr 1e-4 is −0.23 cm (95% CI −0.60 to −0.01). Rotation is not improved: insertion-keyframe rotation errors are 2–4° for every model.

## 3. Against its matched baseline, part focus gains in closed loop

Success (%) on 50 test scenes per task. Same data, recipe (lr 1e-4) and token budget; only the token choice differs.

| variant | insert peg | sort shape | slide block | pooled | Δ pooled vs baseline (p) |
|---|---|---|---|---|---|
| FPS baseline | 26 | 34 | 94 | 51 | – |
| part-aware sampling | **38** | **42** | 90 | **57** | **+5.3** (0.22) |
| part zoom | 34 | 34 | 96 | 55 | +3.3 (0.50) |
| part sampling + zoom | 36 | 38 | 96 | **57** | **+5.3** (0.26) |

Part-aware sampling gains 12 points on insert peg (p = 0.21). None of these differences is significant at 50 scenes per task.

## 4. Ablation: where you zoom matters

Same budget, crops and recipe; only the crop placement differs.

| zoom on | closed-loop success, pooled | position error, insertion keyframes (cm) |
|---|---|---|
| random regions | 49% | 0.71 |
| the part | 55% | 0.40 |
| the whole object | **58%** | 0.43 |

Part vs random zoom: +6 points (p = 0.19) and −0.31 cm (95% CI −0.57 to −0.10). Object vs random zoom: +9.3 points (p = 0.029). Zooming on the task-relevant area helps; part and whole object are about equal.

## 5. A gentler fine-tune and 100 scenes: the gains split by task

Lowering the learning rate removed most of the fine-tuning regression (the lr 1e-4 baseline is 14 points below the released checkpoint). We then compared at lr 1e-5 on 100 scenes per task:

| model | insert peg | sort shape | slide block | pooled |
|---|---|---|---|---|
| released 3DDA | 51 | 40 | 98 | 63 |
| FPS baseline, lr 1e-5 | **59** | 38 | 97 | **65** |
| part sampling + zoom, lr 1e-5 | 42 | **45** | 98 | 62 |
| c2f, lr 1e-5 (no oracle) | 57 | 41 | 96 | **65** |

- **Sort shape:** part sampling + zoom is +7 points over its baseline (p = 0.21), and +5 at lr 2e-5.
- **Insert peg:** it is −17 points (p = 0.009 uncorrected; not significant after correcting for multiple comparisons), even though its insert-peg position error is half the baseline's.
- **c2f (no oracle):** ties its baseline exactly (194 vs 194 of 300). Its learned gate stayed nearly closed.
- **Pooled:** every model is within 2 points of the released checkpoint.

Better aim does not turn into success, so we asked why episodes fail.

## 6. Diagnosis: failures are jams caused by a copied yaw

Simulator replays of `baseline_lr1e5`, 100 scenes per task:

| finding | evidence |
|---|---|
| The policy aims as well in failures as in successes | ~2 mm from the target in both; only 4 of 44 insert-peg failures go to a wrong spoke |
| Failures are jams: the ring sits rotated in the gripper | in-hand yaw deviation 13.3° in failures vs 3.6° in successes (p = 2×10⁻⁶); the arm stalls on the spoke in 42 of 44 failures |
| The rotation is set at the pre-grasp, from the far view | pre-grasp yaw error 7° median on insert peg, 11° on sort shape; the object does not slip (0.00° before the fingers close) |
| The grasp copies the pre-grasp yaw | rotate the executed pre-grasp by ±10°: the grasp follows with slope 0.91–1.03 |
| The copy is visual | 3DDA's history encoder reads positions only; rotating the history input changes predictions by exactly 0.0° |

## 7. Upper bound: fixing that one yaw (privileged)

Success (%) on 100 scenes per task, `baseline_lr1e5`; the corrections use the true object pose **(privileged)**.

| | insert peg | sort shape |
|---|---|---|
| policy | 57 | 41 |
| + release pose corrected (privileged) | 80 (p = 3×10⁻⁵) | **54** (p = 0.007) |
| + pre-grasp yaw aligned to the object (privileged) | **81** (p = 7×10⁻⁵) | 52 (p = 0.052) |

Aligning only the pre-grasp yaw recovers the whole gain on insert peg (+24 points). This is the size of the prize for a fix that needs no oracle.

## 8. First non-oracle fix: DART-style pre-grasp views

We render the arm at the demo pre-grasp rotated by 3–25° and train with the demo's true grasp as the label, so the model must re-estimate the yaw near the object.

- **Short fine-tune** (`dart_lr1e5`, ~7% of the loss on DART views): ties its baseline (194 vs 194 of 300); the grasp still copies (slopes 0.94–1.05).
- **Why:** a probe shows the model never fit the DART views. Even on its own training views the grasp keeps the rotation (follow 1.01).
- **Can it learn them at all?** We measured the training loss on DART views with the true grasp as target minus with the copied grasp as target (positive = still prefers to copy):

| run (~55% DART frames, lr 1e-5) | preference for copying | yaw error on ordinary demo frames |
|---|---|---|
| no DART (baseline) | 1.01 | 0.8° |
| 1000 steps | 0.73 | 1.7° |
| 2000 steps | 0.56 | 2.7° |
| 4000 steps | 0.33 | 4.6° |

The copying prior moves, but slowly, and crowding out the regular demos costs rotation accuracy. A 10× learning rate on the rotation head only makes rotation noisy (7–8° on demo frames). Averaging diffusion samples does not help either: the pre-grasp error is a consistent per-scene bias. (Demo-frame errors are the mean of the two tasks; per-task values are in the full write-up, D.4.)

## 9. Related: our SAM2Act re-implementation

A teammate re-implemented SAM2Act (Fang et al., 2025) in plain PyTorch, loading the official checkpoints ([github.com/ROBO-RHI/SAM2Act](https://github.com/ROBO-RHI/SAM2Act)). Offline:

| | result |
|---|---|
| coarse-to-fine zoom, RLBench `open_drawer` (3 episodes, 9 keyframes) | median position error 0.21 cm (stage 1) → **0.08 cm** (stage 2, 4× zoom) |
| SAM2Act+ memory, MemoryBench `reopen_drawer` (8 episodes) | ambiguous step solved **8/8** with memory vs 2/8 with memory wiped |

It supports the premise of PartZoom: zooming on the region that matters buys precision.

## Takeaways

1. **Part focus works where we aimed it.** It puts 4.7× more of the token budget on the parts and cuts the insertion error by 50–64% at every learning rate.
2. **It beats its matched baseline in closed loop** (+5.3 pooled, +12 on insert peg at lr 1e-4), and zoom placement matters. The gains are not significant at 50 scenes, and with a gentler fine-tune they split by task (sort shape +7, insert peg −17).
3. **Precision was not the bottleneck.** Failures come from the object sitting rotated in the gripper, a pre-grasp yaw that the grasp copies. Fixing that yaw is worth +24 points on insert peg (privileged).
4. **Next (final report):**
   - a long DART run, with DART views from the start and the demos kept at full weight;
   - a separate grasp-yaw correction head;
   - a stall → lift-and-retry rule at release.
