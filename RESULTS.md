# Results: part-aware sampling and part zoom for 3D Diffuser Actor

> **Status: updated 2026-12-02 with the DART fine-tune (non-oracle attempt to remove the copying shortcut; no effect), its ablations (D.4, including the continuation of the fit test to 8000 steps and its closed-loop eval), and the aligned-approach check for the part-focus and c2f models (CT.5).** Round 4 was final on 2026-11-28. Rounds 1–2: 11 variants × 3 tasks × 50 closed-loop episodes (test episodes 0–49), plus all offline evaluations, eval-time sweeps and the clean inference benchmark. Round 3: four of those variants were evaluated on 100 scenes per task (episodes 0–99), and a new matched pair at lr 1e-5 (`baseline_lr1e5`, `both_lr1e5`) was trained and evaluated on 100 scenes and offline. Round 4: symmetry-aware rotation errors for five models, and a new method that uses **no oracle information**, coarse-to-fine zoom (`c2f_lr1e5`, also evaluated with one pass as `c2f_lr1e5_1pass`), trained and evaluated on 100 scenes and offline. After round 4: a failure analysis of the rollout logs and simulator release replays, then an oracle in-hand compensation upper bound, a grasp-yaw trace and a copying test (no new training). Every run completed, so nothing had to be rerun.
>
> **Regions are oracle, privileged simulator information** (DATASET.md §5). Every number with "part", "zoom" or "both" in its name uses ground-truth part boxes. **The round-4 `c2f_*` models do not**: their crops are centred on the current gripper and on the model's own predicted keypose.
>
> Every number below comes from `results/tables.md` (`code/partzoom/make_package.py`), `results/tables_extra.md` (`code/partzoom/extra_tables.py`), `results/tables_100scenes.md` (`code/partzoom/ext_tables.py`) or `results/rotation_symmetry.md` (`code/partzoom/sym_rot.py`). All of them are computed from the raw per-episode files in `results/rollouts/` and `results/offline/`. The per-half splits, the per-task inference times, the c2f gate values and the 1-pass vs 2-pass prediction differences in the round-3 and round-4 sections were computed directly from the same raw files or from the checkpoint, as stated where they appear.

## Key findings

Results on 100 scenes per task (rounds 3 and 4) are marked **[100]**. All others use the 50 scenes per task of the main tables (episodes 0–49), which are also the first half of the 100-scene set.

- **Why episodes fail (failure analysis, no training):** in failed insert-peg and sort-shape episodes the policy aims the gripper as precisely as in successful ones (about 2–3 mm from the target). Only 4 of 44 insert-peg failures go to a wrong spoke. The failures come from **how the object sits in the gripper**, which the policy does not compensate for. On insert peg the ring is rotated in the gripper (in-hand yaw deviation 13.3° vs 3.6°, p = 2×10⁻⁶) and jams on the spoke, which stops the arm 8 mm short in 42/44 failures. On sort shape the shape is offset in the gripper; 38 of 60 failures jam on the sorter and 11 are failed grasps. Policies almost never recover (0–9 late successes per model per task). The policy does not compensate for the in-hand pose and almost never recovers. See **Failure analysis**; the next bullet refines its cause.
- **Where the in-hand rotation comes from, and what fixing it is worth (no training).** [100] With **oracle (privileged)** compensation of the in-hand pose at release, `baseline_lr1e5` rises from 57% to **80%** on insert peg (+23, p = 3×10⁻⁵) and from 41% to **54%** on sort shape (+13, p = 0.007). Applying the same correction on every carry step helps less (64%, 40%). The in-hand rotation is not slip: the object rotates 0.00° (median) before the fingers close, and the aim explains all of the release yaw. It is set at the **pre-grasp keyframe**, predicted from the initial view (offline error 7.0° median, 26° p90 on insert peg, the largest of any keyframe). The grasp step keeps that yaw instead of re-estimating it near the object: rotating the executed pre-grasp by ±10° carries into the grasp with a median slope of 0.91–1.03. The policy reads this from the images. It cannot read it from proprioception, because 3DDA's history encoder uses only positions, and rotating the history input changes nothing (exactly 0.0°). With the pre-grasp yaw aligned to the object (**privileged**), insert peg reaches **81%** (+24, p = 7×10⁻⁵), the same as the oracle release correction. Sort shape reaches 52% (+11, p = 0.052). So the root cause is the far-view pre-grasp yaw estimate plus a learned keep-the-current-yaw shortcut. Part zoom and c2f do not reduce the pre-grasp error. See **Copying test** and **In-hand compensation**.
- **The first non-oracle fix, a DART fine-tune, had no effect, because the model never learned the DART samples.** [100] `dart_lr1e5` is trained with rendered pre-grasp views rotated by 3–25° and the true grasp as label. It ties its matched baseline on success (194/300 vs 194/300, 33 wins and 33 losses) and still copies the pre-grasp yaw: copying-test slopes 0.94–1.05. A probe shows why: even on the exact rotated views it was trained on, its predicted grasp keeps the rotation (follow 1.01, the same as the baseline's 1.01). The DART signal (about 7% of the training loss at lr 1e-5) did not take hold. See **DART fine-tune**. **Ablations (D.4):** the model can barely learn the DART views. Its loss on them is 3.6× lower with the copied grasp as target than with the true grasp. More DART views (`dart8_p1`) hardly change that and cost 10 points on insert peg (49 vs 59, p = 0.099). Making DART frames ~55% of the loss shrinks the preference for copying slowly (0.73, 0.56, 0.33 after 1000, 2000, 4000 steps; baseline 1.01), while the yaw error on ordinary demo frames grows from under 1° to 4–5°. A 10× faster rotation head makes rotation noisy rather than right. The pre-grasp yaw error is a per-scene bias, so averaging diffusion samples does not help.
- **No configuration beats the released 3DDA checkpoint.** [100] All eight configurations evaluated on 300 episodes are within 2 points of the released checkpoint's **63% (189/300)**, and none differs significantly from it (paired McNemar):
  - `baseline_lr1e5`: 65% (194/300), +1.7, p = 0.60
  - `c2f_lr1e5` (round 4, no oracle): 65% (194/300), +1.7, p = 0.60
  - `released_part`: 63% (190/300), +0.3, p = 1.00
  - `baseline_lr2e5`: 63% (189/300), 0.0, p = 1.00
  - `c2f_lr1e5_1pass` (round 4, no oracle): 63% (188/300), −0.3, p = 1.00 (29/30; computed from the rollout files, not in `tables_100scenes.md`)
  - `both_lr1e5`: 62% (185/300), −1.3, p = 0.72
  - `both_lr2e5`: 61% (184/300), −1.7, p = 0.64

  On the 50-scene set the released checkpoint still has the top pooled result (98/150), one episode ahead of `baseline_lr1e5` and `c2f_lr1e5_1pass` (97/150).
- **Round 4: coarse-to-fine zoom without oracle regions exactly ties its matched baseline.** [100] `c2f_lr1e5` and `baseline_lr1e5` both solve 194/300 (65%), with 28 wins and 28 losses (p = 1.00). Per task the gaps are −2 (insert peg), +3 (sort shape) and −1 (slide block), none significant. With only the first pass, `c2f_lr1e5_1pass` is −2.0 (p = 0.52). The second pass adds +2.0 over the first (p = 0.46). The method does not show the insert-peg drop of the oracle part-zoom models (57% vs 42% for `both_lr1e5`).
- **The c2f model learned to almost ignore its fine tokens.** The zero-initialised gate that blends in the fine cross-attention ends training at |tanh(gate)| = 0.004 on average (maximum 0.02 over 120 channels), so the fine path contributes at most about 2% of any feature channel. Offline, the 2-pass and 1-pass predictions differ by a median of 0.05 cm, and their position errors are identical (Δ 0.00 cm, CI [−0.01, +0.01]). In effect, c2f as trained is the lr 1e-5 baseline at twice the inference cost.
- **Rotation is not the bottleneck on held-out demo states once symmetry is accounted for.** Scoring rotation modulo the ring's and shapes' symmetry and the gripper's 180° symmetry cuts the all-keyframe error from 14.8–16.1° to 3.3–3.9° for every model. At interaction keyframes the symmetry-aware error is 2.2–2.8° on average, with a median of 0.9–1.4°, and at most 1% of them (pooled) are more than 20° off. The round-3 observation that the zoom models had twice the insert-peg rotation error (5.5° vs 2.7°) is mostly symmetry-equivalent orientations: symmetry-aware it is 2.9° vs 2.2°. These are teacher-forced, single-step errors; they do not rule out rotation errors in the states the policy reaches on its own in closed loop.
- **Part sampling + part zoom does not beat its matched baseline. On 100 scenes it is slightly behind at both low learning rates.** [100] `both_lr2e5` vs `baseline_lr2e5`: −1.7 points pooled (p = 0.64). `both_lr1e5` vs `baseline_lr1e5`: −3.0 (p = 0.33). Round 2 reported +2.0 for the lr 2e-5 pair on 50 scenes (p = 0.74). That did not hold up: on the 50 new scenes (episodes 50–99) alone, the pair is −5.3.
- **At low learning rates the methods consistently do worse on insert peg.** [100] −13 points at lr 2e-5 (p = 0.060) and −17 at lr 1e-5 (p = 0.009), against small, non-significant gains on sort shape (+5 and +7). p = 0.009 is the only nominal p < 0.05 among round 3's 36 tests on 100 scenes, and it does **not survive a multiple-comparison correction** (Holm over the 8 matched-pair tests: adjusted p = 0.076). Still, the direction is the same at both learning rates and in both halves of the test set.
- **lr 1e-5 is no better than lr 2e-5.** [100] Baseline +1.7 (p = 0.60), part sampling + zoom +0.3 (p = 1.00).
- **With a gentle learning rate the baseline shows no fine-tuning regression.** [100] `baseline_lr2e5` ties the released checkpoint (0.0, p = 1.00) and `baseline_lr1e5` is +1.7 (p = 0.60). Round 2's −4 for `baseline_lr2e5` was partly a property of episodes 0–49, where the released checkpoint did unusually well (65% there vs 61% on episodes 50–99). At lr 1e-4 the regression is real: fine-tuning drops the released model from 65% to 51% (−14, p = 0.001), and the lr 2e-5 baseline is significantly better than the lr 1e-4 one (+10, p = 0.008).
- **Against the matched baseline at lr 1e-4, every method is ahead, but none significantly.** Pooled gains: part-aware sampling +5.3 points (p = 0.22), part zoom +3.3 (p = 0.50), both +5.3 (p = 0.26), mostly on insert peg (+8 to +12). At lr 2e-5 and 1e-5 the gap disappears or reverses (see above). So the lr 1e-4 "gain" most likely reflects the methods partly compensating for a poorly tuned recipe, not a genuine improvement.
- **Applied zero-shot to the released weights, the methods do not help.** Part sampling −3.3 (p = 0.38) and part zoom −6.0 (p = 0.14), both not significant. [100] Zero-shot part sampling is level with the released checkpoint (+0.3, p = 1.00).
- **Focused zoom beats random-region zoom, but there is no evidence that focusing on the *part* beats focusing on the whole object.** Pooled success: whole-object zoom 58%, part zoom 55%, random-region zoom 49%. Only object vs random is significant (+9.3, p = 0.029). Part vs random is +6.0 (p = 0.19). Part vs object is −3.3 (p = 0.54).
- **Offline, zoom clearly lowers the position error of interaction keyframes, but this does not carry over to closed loop.** Pooled error at lr 1e-4: both 0.35 cm vs baseline 0.57 cm, with a paired bootstrap CI that excludes 0. On insert peg the error falls from 0.63 to 0.23 cm (lr 1e-4) and from 0.54 to 0.27 cm (lr 1e-5). Yet `both_lr1e5` is 17 points *worse* than `baseline_lr1e5` on insert peg in closed loop. Round 3 suggested the zoom models' higher insert-peg rotation error (5.5° vs 2.7° at lr 1e-5) as an explanation. Round 4 weakens this considerably: scored with the symmetries taken into account, the offline gap is 2.9° vs 2.2°. The insert-peg drop therefore remains unexplained. The effect also fades once region localisation is off by more than about 1 cm (see the sweeps).
- **Cost is small for the oracle methods; c2f doubles it.** On an idle T4, part sampling adds 9% to the time per step, zoom adds 1% and both add 8% (1.86 → 2.01 s/step). Peak GPU memory is unchanged. The 2-pass c2f model runs the full 100-step denoising twice per step: under identical GPU sharing it took 6.51 s/step vs 3.42 s/step for one pass (1.9×; round 4, not a clean benchmark).

![success rates](figs/success_rates.png)

*Figure: closed-loop success per task and variant on the 50-scene main test set (episodes 0–49), with Wilson 95% CIs. The dashed line is the released checkpoint. The 100-scene results are in the round-3 and round-4 sections below. Regenerate with `python partzoom/make_fig.py`.*

## DART fine-tune: teaching the grasp to re-estimate the yaw (no oracle) had no effect

The copying test pointed to a non-oracle fix: training data in which the pre-grasp yaw is wrong but the grasp label is right (CT.4). This section tests it. Code: `code/partzoom/dart_gen.py`, `main_partzoom.py --dart_dir/--dart_p`, `dart_selftest.py`, `dart_summary.py`, `dart_probe.py`, `tmux/dart.sh`, `tmux/dart2.sh`. Raw outputs: `results/dart.md`; per-episode data: `results/rollouts/dart_lr1e5/`, `results/copy/dart_lr1e5/`, `results/dart_probe/`; checkpoint: `checkpoints/dart_lr1e5/`.

> **No privileged information at test time.** The simulator is used only to render training views. The policy is evaluated exactly like every other model.

### D.1 Setup

- **Data** (`dart_gen.py`). For each training demo (insert peg, sort shape), the scene is re-simulated from its stored seed, the arm is moved to the demo's pre-grasp rotated by δ about the gripper axis, and the four cameras are rendered as in the original data.
  - Two alternatives per demo, δ uniform in 3–25° with opposite signs (3–15° for the star, whose 36° symmetry period would make larger rotations ambiguous). Cylinder skipped (continuous symmetry).
  - An alternative is rejected if planning fails, if the tip misses the commanded pose (> 3 mm or > 1°), or if the object to be grasped moved. Accepted: insert peg 200/200, sort shape 148/154.
  - Reproduction check: the re-simulated initial frame matches the stored one (point-cloud difference about 3×10⁻⁵). At δ = 0 the re-rendered pre-grasp matches the stored frame, except that the planner sometimes reaches the same tip pose with a different arm configuration, which is also what the policy meets at test time.
- **Training** (`dart_lr1e5`). Exactly the `baseline_lr1e5` recipe (4000 iterations, lr 1e-5, same seed). The only difference: during training, frame 1 of an episode (robot at the pre-grasp; label = the grasp) is replaced with probability 0.5 by a rendered alternative. Its images and current gripper pose change; **the label stays the demo's true grasp**. A loader self-test (`dart_selftest.py`) checks that the swap happens at the requested rate, never in validation, and never changes the label.

### D.2 Results: no change on any measure

Closed-loop success on the same 100 test scenes per task:

| task | `baseline_lr1e5` | `dart_lr1e5` | Δ (wins/losses, McNemar p) |
|---|---|---|---|
| insert peg | 59/100 | 57/100 | −2 (16/18, 0.86) |
| sort shape | 38/100 | 40/100 | +2 (14/12, 0.85) |
| slide block | 97/100 | 97/100 | 0 (3/3, 1.00) |
| **pooled** | **194/300** | **194/300** | **0.0** (33/33, 1.00) |

The mechanism it targeted is unchanged as well:

| measure | `baseline_lr1e5` | `dart_lr1e5` |
|---|---|---|
| copying-test slope, insert peg +10° / −10° (1 = copies) | 1.00 / 1.03 | 1.05 / 1.01 |
| copying-test slope, sort shape +10° / −10° | 0.91 / 0.99 | 0.97 / 0.94 |
| closed-loop grasp yaw error, insert peg, median [p90] | 5.8° [20.8] | 8.1° [22.7] (paired Wilcoxon p = 0.08) |
| closed-loop grasp yaw error, sort shape, median [p90] | 18.9° [81.4] | 19.4° [97.4] (p = 0.71) |
| offline yaw error, insert peg kf0 (pre-grasp) / kf1 (grasp), median | 7.0° / 0.7° | 8.3° / 1.0° |
| offline yaw error, sort shape kf0 / kf1, median | 10.9° / 1.0° | 11.6° / 1.2° |

### D.3 Probe: the DART model did not fit its own training views

`dart_probe.py` asks the question directly, without a closed loop. For each rotated view, the model makes one prediction from frame-1 inputs set up as in training: the view's images, a gripper history ending at the rotated pose, and fixed diffusion noise. We measure **follow** = (yaw of the predicted grasp relative to the demo's true grasp) / δ, modulo the effective symmetry of a gripper pose.
- follow = 1: the grasp keeps the rotated pre-grasp yaw (copy).
- follow = 0: the model rotates back to the true grasp, which is what DART trains it to do.

Views probed:
- the 348 × 2 rotated views `dart_lr1e5` was trained on;
- 74 × 2 views rendered the same way for **held-out val demos** (`data/partzoom/dart_val`).

Each view is probed with 2 noise seeds. The control is the unrotated demo frame 1.

| task | views | model | n | follow, median [IQR] | share rotating back (follow < 0.5) | control: yaw error on the demo frame, median |
|---|---|---|---|---|---|---|
| insert peg | training views | `baseline_lr1e5` | 400 | 1.01 [0.94, 1.07] | 0% | 0.64° |
| insert peg | training views | `dart_lr1e5` | 400 | 1.01 [0.93, 1.08] | 1% | 1.06° |
| insert peg | held-out val views | `baseline_lr1e5` | 80 | 0.97 [0.92, 1.04] | 0% | 0.63° |
| insert peg | held-out val views | `dart_lr1e5` | 80 | 0.98 [0.88, 1.06] | 0% | 0.85° |
| sort shape | training views | `baseline_lr1e5` | 306 | 1.00 [0.94, 1.06] | 0% | 0.78° |
| sort shape | training views | `dart_lr1e5` | 306 | 0.99 [0.90, 1.07] | 0% | 1.00° |
| sort shape | held-out val views | `baseline_lr1e5` | 68 | 0.99 [0.93, 1.04] | 1% | 0.64° |
| sort shape | held-out val views | `dart_lr1e5` | 68 | 0.99 [0.87, 1.08] | 3% | 1.03° |

**`dart_lr1e5` copies the rotated pre-grasp yaw just as much as the baseline does, even on the exact views it was trained to correct** (follow ≈ 1.0, almost no view rotates back). The IQR is only slightly wider. The fine-tune did not fit the DART samples, so the null result in D.2 is not a failure to generalise from training to test. The training signal never took hold.

Checks on the training path:
- The loss is computed on the trajectory endpoint, which for swapped samples is the demo's true grasp.
- Camera order matches.
- The self-test confirms the swap rate.

Likely reason: dose. At batch 4 over 3 tasks with p = 0.5, and only frame 1 swappable, about 1.3 of the 20 frames in a batch are DART frames (about 7% of the loss), at lr 1e-5 for 4000 steps on top of a strong released prior. Section D.4 tests this with ablations.

### D.4 Ablations: can the model learn the DART views at all?

D.3 shows that `dart_lr1e5` never fit its own DART views. These ablations ask why, without closed-loop runs for most of them. Code: `main_partzoom.py --dart_extra K` (append K extra DART frames to every training sample; self-test `dart_extra_test.py`), `--fast_keys` (a higher lr for matching parameters), `dart_losscheck.py`, `probe_quick.py`, `tmux/abl.sh`, `tmux/fit.sh`, `tmux/fit_long.sh`, `tmux/fit_long2.sh`, `tmux/finish_abl.sh`. Raw numbers: `results/dart_ablations.md`.

**Runs.** All start from the released weights at lr 1e-5, like `baseline_lr1e5`.

| run | what changes vs `dart_lr1e5` | DART frames, share of the loss (approx.) | steps |
|---|---|---|---|
| `dart_lr1e5` | (D.1) 2 views per demo, frame 1 swapped with p = 0.5, 3 tasks, batch 4 | ~7% | 4000 |
| `dart8_p1` | 8 views per demo (`dart` + `dart_more`), p = 1 | ~13% | 4000 |
| `fit_x4` | fit test: insert peg + sort shape only, batch 2, p = 1, plus 4 extra DART frames per sample | ~55% | 1000 ¹ |
| `fit_x4_s2000`, `fit_x4_s4000` | `fit_x4` continued (same settings, resumed with optimizer state) | ~55% | 2000, 4000 |
| `fit_rh` | `fit_x4`, plus the rotation head (`rotation_proj`, `rotation_self_attn`, `rotation_predictor`; 0.3M of 42M parameters) at lr 1e-4 | ~55% | 1000 ¹ |

¹ Launched for 1500 steps, but `last.pth` is only written every `val_freq` = 1000 steps, so the evaluated checkpoint is step 1000.

A sixth run, `dpol_p1`, would have trained on views at the policy's **own** predicted pre-grasps (`data/partzoom/dart_policy`, 6 seeds per demo, relabelled to the nearest symmetric equivalent of the demo grasp). The views were generated, but the training was cancelled once the fit tests showed that the bottleneck is learning the views at all, not their realism.

**Two measures, mostly without closed loop.**
- *Loss check* (`dart_losscheck.py`). On 60 DART training views (10 demos per task × 3 views, 16 noise/timestep draws each, identical for both targets), the diffusion training loss is computed twice: with the true grasp as the target (what DART trains), and with the **copied** grasp (the true grasp rotated by δ about the gripper axis, what a copying model predicts). *Preference for copying* = loss(true) − loss(copied); positive means the model still prefers to copy.
- *Probe* (`dart_probe.py --limit 20 --seeds 1`): follow on 160 + 158 `dart8` training views (20 demos per task) and on the 40 + 34 held-out val views, as in D.3. Because the fine-tunes add prediction noise, follow is also reported on the views with |δ| ≥ 15°, where a few degrees of noise matter least.

| run | loss: true / copied target | preference for copying | views preferring the true grasp | follow, training views: peg / sort | follow, \|δ\| ≥ 15° (76 + 51 views): peg / sort | follow, held-out views: peg / sort | yaw error on unrotated demo frames: peg / sort |
|---|---|---|---|---|---|---|---|
| `baseline_lr1e5` (no DART) | 1.40 / 0.39 | 1.01 | 0% | 1.00 / 1.00 | 1.00 / 0.99 | 0.97 / 0.98 | 0.9° / 0.8° |
| `dart_lr1e5` | 1.34 / 0.41 | 0.93 | 0% | 1.01 / 0.99 ² | – | 0.98 / 0.99 ² | 1.1° / 1.0° ² |
| `dart8_p1` | 1.29 / 0.48 | 0.82 | 0% | 0.98 / 0.97 | 0.98 / 0.98 | – | 1.6° / 1.8° |
| `fit_x4` (1000 steps) | 1.24 / 0.51 | 0.73 | 0% | 1.00 / 1.00 | 1.01 / 0.99 | 1.00 / 0.97 | 1.5° / 1.9° |
| `fit_x4_s2000` | 1.18 / 0.62 | 0.56 | 2% | 0.96 / 0.92 | 0.97 / 0.92 | 1.03 / 0.98 | 2.9° / 2.5° |
| `fit_x4_s4000` | 1.06 / 0.73 | **0.33** | 8% | 0.92 / 0.91 | **0.82** / 0.90 | 0.97 / 0.88 | 5.2° / 4.0° |
| `fit_rh` (1000 steps, rotation head ×10 lr) | 1.11 / 0.81 | 0.30 | 12% | 0.97 / 0.76 | 0.97 / 0.94 | 0.89 / 0.87 | 8.2° / 6.6° |
| `fit_x4_s6000` | 1.05 / 0.78 | 0.27 | 3% | – ³ | – ³ | 0.99 / 0.70 | 7.3° / 4.3° ³ |
| `fit_x4_s8000` | 1.00 / 0.77 | **0.23** | 10% | 0.58 / 0.70 | **0.58** / 0.80 | 1.18 / 0.75 | **12.2° / 5.9°** |

² Full probe from D.3 (all 400 + 306 `dart` training views, 2 seeds), not the `dart8` subset.

³ At 6000 steps only the held-out probe was run (`tmux/fit_long2.sh` runs the training-view probe at 8000 steps); the demo-frame error is therefore on the held-out demo frames, which give 6.1° / 3.4° at 4000 steps and 10.2° / 5.3° at 8000.

**Reading.**
- **The fine-tunes barely learn the DART views.** The baseline's loss is 3.6× lower with the copied target than with the true one, on every view. Raising the DART share from ~7% to ~13% (`dart8_p1`) moves almost nothing. At ~55% the preference for copying shrinks steadily but slowly: 0.73, 0.56 and 0.33 at 1000, 2000 and 4000 steps (0.28, 0.17 and 0.12 loss units per 1000 steps). Even at 4000 steps, only 8% of the training views prefer the true grasp, and on large rotations the predicted grasp still keeps 82% (peg) and 90% (sort) of the rotation on the very views it is trained on.
- **Continued to 8000 steps, the preference keeps shrinking but does not flip:** 0.27 at 6000 and 0.23 at 8000 steps (0.03 and 0.02 per 1000 steps, slowing further). At 8000 steps the training views finally move: follow on large rotations is 0.58 on peg (46% of views below 0.5) and 0.80 on sort. But the rotation on ordinary demo frames becomes much worse (12.2° on peg, 5.9° on sort, from 0.9° / 0.8° before DART), so much of that drop is noise, not a learned correction.
- **What is learned does not clearly transfer to held-out views.** Follow on held-out views stays at 0.88–1.03 up to 4000 steps (at most 40 views per task, of which only 18 and 10 have |δ| ≥ 15°). At 8000 steps it is 1.18 on peg and 0.75 on sort.
- **Learning the views costs rotation accuracy.** The yaw error on the unrotated demo frames, which every model gets right to within 1° before DART, grows with the DART training: 1.5–1.9° at 1000 steps, 4–5° at 4000. Part of the drop in follow is this noise: the follow IQR widens in both directions (0.49–1.48 on peg at 4000 steps).
- **A faster rotation head is not the answer.** With lr 1e-4 on the rotation head, the preference gap falls fastest (0.30 after 1000 steps), and follow on sort-shape training views drops to 0.76. But the predictions become noisy rather than correct: follow on large rotations barely moves (0.97 / 0.94), the IQR spans 0.23–1.47, and the demo-frame yaw error rises to 7–8°.
- **Closed loop, `dart8_p1`** (100 scenes per task, vs `baseline_lr1e5`): insert peg 49 vs 59 (−10; 10 wins, 20 losses; McNemar p = 0.099), sort shape 44 vs 38 (+6; 13/7; p = 0.26). The insert-peg copying-test slopes are unchanged (+10°: 1.00 vs 1.00; −10°: 1.00 vs 1.03), as is the closed-loop grasp yaw error on insert peg (median 6.7° vs 5.8°, paired Wilcoxon p = 0.67). Slide block 95 vs 97 (p = 0.69); pooled 188 vs 194 of 300 (−2.0; 25 wins, 31 losses; p = 0.50). The sort-shape slopes are also unchanged (+10°: 0.98 vs 0.91; −10°: 1.00 vs 0.99).
- **Closed loop, `fit_x4_s8000`** (100 scenes per task, vs `baseline_lr1e5`): insert peg 43 vs 59 (−16; 14 wins, 30 losses; McNemar p = 0.023), sort shape 30 vs 38 (−8; 12/20; p = 0.22); pooled 73 vs 97 of 200 (−12.0; 26/50; p = 0.008). Slide block was not evaluated (the fit test trains on insert peg and sort shape only). The closed-loop grasp yaw error on insert peg more than doubles (median 14.0° vs 5.8°, p90 35.5° vs 20.8°; 20% vs 47% of scenes within 5°; paired Wilcoxon p = 1.4e-06). The insert-peg copying-test slopes drop (+10°: 0.80 vs 1.00; −10°: 0.87 vs 1.03), but with a much wider IQR (0.37–1.32 and 0.47–1.18, vs 0.91–1.14): the grasp keeps less of the approach yaw because it is noisier, not because it corrects it. The sort-shape copying test was not run at 8000 steps.

**A related check: is the pre-grasp yaw error just sampling noise?** If it were, averaging several diffusion samples at test time would be a cheap non-oracle fix. It is not (`kf0_seed_spread.py` on the offline pose dumps, 2 seeds per held-out demo, kf0 = pre-grasp):

| model | task | demos | median abs. yaw error, one sample | of the mean of 2 samples | median difference between the 2 samples |
|---|---|---|---|---|---|
| `released` | insert peg | 20 | 7.2° | 7.3° | 1.1° |
| `released` | sort shape | 17 | 11.3° | 11.1° | 1.6° |
| `baseline_lr1e5` | insert peg | 20 | 7.0° | 7.6° | 9.4° |
| `baseline_lr1e5` | sort shape | 17 | 10.9° | 11.3° | 4.1° |

The released model gives nearly the same pre-grasp yaw for both seeds but is 7–11° off: the error is a per-scene bias of the far-view estimate. The fine-tuned model is noisier between seeds, but its samples mostly err in the same direction, so averaging them does not help either.

**What this means for the fix.** The copying behaviour is deeply embedded in the released weights. Those were trained on demos where the grasp yaw always equals the pre-grasp yaw, so "keep the current yaw" is always right in the data. A short, low-lr fine-tune cannot overwrite it from rendered views. A high lr, or enough DART dose to start overwriting it, costs the rotation accuracy the model already has. A DART-style fix would therefore need DART views in training for much longer, or from the start, with the regular demos kept at full weight. See **What to try next** in the README.

## Copying test: the grasp keeps the pre-grasp yaw, and it does so from vision, not proprioception

This follows up on IC.3, which inferred that the grasp step copies the pre-grasp yaw but did not test it (IC.4, run 1). Everything here uses `baseline_lr1e5`, with no training. Raw script outputs are in `results/copy_test.md` and per-episode data in `results/copy/`. Code: `code/partzoom/copy_test_offline.py`, `comp_eval.py --pre_delta`, `copy_summary.py`, `tmux/copy_a.sh`, `tmux/copy_b.sh`.

> **The `align` condition is oracle, privileged simulator information.** It reads the object's true pose to rotate the pre-grasp. It is an upper bound, not a method. The ±10° conditions use no privileged information (the object pose is read only to measure).

### CT.1 Test A (offline): the model does not read the rotation of its gripper history

On the 40 validation demos (20 per task, 2 seeds), I rotated the gripper-history input by ±5°, ±10° and ±20° about the gripper axis, with the images unchanged and identical diffusion noise. The predicted pose did not change at all: the yaw response is 0.0° at every keyframe for every δ, the position change is 0.0 mm, and the gripper open/close prediction never flips. This is exact, not approximate. 3DDA's gripper-history encoder uses only the history **positions**: `Encoder._encode_gripper` in `code/diffuser_actor/utils/encoder.py` reads `gripper[..., :3]`, and the diffusion starts from zero conditioning. Our subclass and c2f use the same encoder. **The policy has no proprioceptive access to its own yaw.**

### CT.2 Test B (closed loop): rotate the executed pre-grasp, see whether the grasp follows

On the 100 test scenes per task (same seeds and harness as IC.2), the policy's first command (the pre-grasp, gripper open) was rotated by δ about the gripper axis before execution. Images and gripper pose then agree, as in a real deployment. For δ = 0 and ±10°, the episode stops after the grasp. Slope = (grasp aim(δ) − grasp aim(0)) / (−δ). A slope of 1 means the grasp keeps the rotated pre-grasp yaw; 0 means it re-estimates the yaw from the object. Grasp aim = object yaw in the gripper frame before the fingers close, relative to the expert grasp. Cylinder excluded.

| task | δ | n | slope, median [IQR] | grasp command vs current gripper yaw, median abs. (deg) | grasp aim abs. yaw, median (deg) |
|---|---|---|---|---|---|
| insert peg | 0 | 100 | – | 1.0 | 5.8 |
| insert peg | +10° | 100 | **1.00** [0.91, 1.12] | 0.8 | 10.2 |
| insert peg | −10° | 100 | **1.03** [0.91, 1.14] | 0.8 | 11.0 |
| insert peg | `align` (**privileged**) | 100 | – | 0.7 | 0.7 |
| sort shape | 0 | 83 | – | 0.9 | 18.9 |
| sort shape | +10° | 82 | **0.91** [0.72, 1.07] | 1.2 | 18.8 |
| sort shape | −10° | 83 | **0.99** [0.81, 1.11] | 0.8 | 26.1 |
| sort shape | `align` (**privileged**) | 83 | – | 0.9 | 0.9 |

- **The grasp keeps the pre-grasp yaw.** In both directions and on both tasks, about all of a 10° pre-grasp rotation carries into the grasp (median slope 0.91–1.03). The grasp command is within about 1° of the gripper's current yaw in every condition.
- **It does so from vision.** CT.1 rules out proprioception: the model never reads its own yaw. It must keep the yaw from what it sees of the gripper. The wrist camera rotates with the gripper, and the gripper is in the point cloud. The result is still the shortcut IC.3 described ("keep the current yaw"), learned because pre-grasp and grasp yaw are identical in the demos (0.08°). But it is read from the images, so it cannot be removed by perturbing the history input.
- **Nondeterminism.** The δ = 0 run is compared with the ±10° runs, not with the IC.2 `none` run. Repeated δ = 0 runs differ from IC.2 by a median of 0.65° in grasp aim (39 of 100 scenes > 1°, a few up to 64°), because the diffusion sampler is not bit-exact on the GPU. That adds about 0.07 of noise to a per-scene slope at δ = 10°.

### CT.3 What a correct pre-grasp yaw is worth (privileged upper bound)

With `align`, only the first command is changed. The policy runs the rest of the episode on its own (full episodes, max 12 steps).

| task | `none` (IC.2) | pre-grasp `align` (**privileged**) | Δ vs `none` (wins/losses, McNemar p) | release correction (IC.2, **privileged**) |
|---|---|---|---|---|
| insert peg | 57/100 | **81/100** (72–87) | **+24 (30/6, p = 7×10⁻⁵)** | 80/100 |
| sort shape | 41/100 | 52/100 (42–62) | +11 (19/8, p = 0.052) | 54/100 |
| – cube | 4/21 | 7/21 | | 9/21 |
| – cylinder (not rotated) | 12/17 | 10/17 | | 14/17 |
| – moon | 13/20 | 19/20 | | 16/20 |
| – star | 10/19 | 9/19 | | 15/19 |
| – triangular prism | 2/23 | 7/23 | | 0/23 |

- **Insert peg:** aligning the pre-grasp yaw alone recovers the whole oracle release-correction gain (81 vs 80). The arm stalls at release in 11 of 100 episodes (21 under `none`). **On insert peg, the pre-grasp yaw estimate explains the failure mode that IC.2 corrected.**
- **Sort shape:** +11 (p = 0.052, not significant at 0.05), close to the release correction (+13).
  - The shapes respond differently. The moon nearly always succeeds (19/20), and the prism improves (7/23, against 0/23 with release correction, consistent with that correction's prism reference being wrong, IC.2). The star does not gain (9 vs 10), while release correction gave 15. One possible reason, **not tested**, is the gripper-flip ambiguity of the single expert reference (IC.2): aligning to the nearest equivalent of the reference may not match the release pose the policy then predicts for the star.
  - The cylinder is never rotated (δ = 0), yet it went from 12 to 10. That is a direct measure of the run-to-run noise.
  - 44 of 100 sort-shape episodes still stall at release, as under `none` (49): the cube and prism release-position error of IC.2 remains.

### CT.5 Does part focus or zoom help once the yaw is right? No (privileged check)

Precision was not the bottleneck on its own (CT.3), but it might matter once the yaw is fixed. We ran the same `align` condition, and the matching `none` control, for the part-focus model (`both_lr1e5`, part tokens + part zoom, **oracle part boxes**) and the non-oracle coarse-to-fine model (`c2f_lr1e5`), on the same 100 scenes per task (`tmux/zoom_align.sh`, `comp_eval.py` now passes `--token_mode/--zoom/--region_source/--c2f`; summary `zoomalign_summary.py`; raw files `results/zoomalign/`). The `baseline_lr1e5` rows are the CT.3 runs.

| task | model | `none` | pre-grasp `align` (**privileged**) | gain from `align` (wins/losses, p) | vs `baseline_lr1e5` under `align` (wins/losses, p) |
|---|---|---|---|---|---|
| insert peg | `baseline_lr1e5` | 57 | 81 | +24 (30/6, 7×10⁻⁵) | – |
| insert peg | `c2f_lr1e5` | 50 | 81 | +31 (34/3, 1×10⁻⁷) | **±0 (9/9, p = 1.0)** |
| insert peg | `both_lr1e5` | 44 | 66 | +22 (29/7, 3×10⁻⁴) | **−15 (6/21, p = 0.006)** |
| sort shape | `baseline_lr1e5` | 41 | 52 | +11 (19/8, 0.052) | – |
| sort shape | `c2f_lr1e5` | 41 | 54 | +13 (17/4, 0.007) | +2 (14/12, p = 0.85) |
| sort shape | `both_lr1e5` | 39 | 52 | +13 (21/8, 0.024) | ±0 (14/14, p = 1.0) |

Without `align`, the two models are −7 (c2f, p = 0.23) and −13 (both, p = 0.066) vs the baseline on insert peg, and −2 / 0 on sort shape; within the run-to-run noise of R3/R4 (in the main closed-loop runs they scored 57 and 42 on insert peg).

- **With the yaw aligned, coarse-to-fine zoom adds nothing.** On insert peg it ties the baseline exactly (81 vs 81, 9 scenes each way), with the same grasp quality: yaw deviation before the fingers close 0.9° vs 0.7° (median), position 1.2 mm for both.
- **Part tokens + part zoom are worse.** With the approach yaw already correct, 27% of `both_lr1e5` grasps on insert peg end more than 3° off in yaw (baseline 2%, c2f 4%; 22% vs 4–5% on sort shape), and its success is lower even among the good grasps (74% vs 82% for grasps within 3°). The grasp step itself is less accurate with the part-focused token set.
- **Sort shape is capped elsewhere.** All three models reach 52–54 with `align`: the release error of IC.2 / FA.3 remains, whatever the observation encoding.
- **Consequence:** the probe-guided approach (yaw-diagnostics branch) is bounded by `align`, so porting it to `c2f_lr1e5` could at best match what it gives on the baseline, and on `both_lr1e5` less. It was not ported.

### CT.4 What this changes

- **The mechanism is visual, not proprioceptive.** IC.3 and IC.4 described a shortcut of copying the gripper-*history* yaw, and proposed history-yaw noise as a fix. CT.1 shows that is impossible (the model does not read that input), so **history-yaw noise or dropout would have no effect**. IC.4 run 2's first option is withdrawn.
- **What would fix it:** (*tried, see* **DART fine-tune**: *the first attempt did not fit the DART samples; the ablations in D.4 show that a fine-tune learns them only slowly and at a cost in rotation accuracy, so this remains untested at an effective dose*.) Training data in which the pre-grasp yaw is wrong but the grasp yaw is right. That is IC.4 run 2's second option, DART-style demos whose pre-grasp has a random yaw offset (for example ±15°) while the grasp keyframe keeps the true yaw. The model then sees a misaligned gripper above the object and learns to rotate. Test B, rerun after fine-tuning, measures directly whether the shortcut is gone (the slope should fall toward 0), and `align` bounds the gain: about +24 on insert peg, +11 on sort shape.
- **A cheaper alternative, also non-oracle:** make the first, far-view yaw estimate better. It is the largest yaw error of any keyframe (IC.3), and part zoom and c2f did not reduce it.
- **Not tested here:** which visual cue carries the yaw. The wrist camera is the likely candidate. Masking the wrist camera in test B would show whether it is the cue, but the model was trained with it, so the result would be hard to read.

## In-hand compensation and where the grasp yaw error comes from (after the failure analysis)

Two experiments with no training, both on `baseline_lr1e5` and the same 100 test scenes per task (episodes 0–99, same seeds and harness as the rollouts): FA.5 runs 1 and 2. Raw script outputs are in `results/compensation.md` and per-episode data in `results/comp/`. Code: `code/partzoom/comp_eval.py`, `comp_summary.py`, `grasp_trace.py`, `trace_summary.py`, `offline_kf_yaw.py`, `demo_inhand_ref.py`, `inhand.py`, `tmux/comp.sh`.

> **The `release` and `carry` conditions below are oracle, privileged simulator information.** They read the object's true pose in the gripper from the simulator. They are upper bounds, not methods. The `none` condition, the grasp trace and the offline table use no privileged information at evaluation time (the trace reads object poses only to measure, not to act).

### IC.1 Setup

- **Expert in-hand reference** (`demo_inhand_ref.py`): live scripted expert demos (fresh random scenes, not the test seeds). Records the object's pose in the gripper frame on the last frame before the gripper opens. The expert grasps very consistently:
  - ring: 20 demos, yaw spread ≤ 0.42°, planar spread ≤ 1.4 mm;
  - shapes: 4–8 demos per shape (demos more than 3 mm from the per-shape median position were dropped as glitches: 2 prism, 2 moon, 4 cylinder), yaw spread ≤ 3.5°, planar spread ≤ 1.8 mm.
  - The expert holds the prism off-centre, at (4.4, 9.3) mm.
- **Correction** (`comp_eval.py`): when the object is held, the commanded gripper pose is replaced by `T_cmd · H0 · H⁻¹`. H is the measured in-hand pose. H0 is H with its yaw about the gripper axis set to the nearest symmetric equivalent of the expert's, and its planar offset set to the expert's (height and tilt kept). The object then ends where it would if it sat in the gripper as in the demos.
  - `release`: applied only at the release step.
  - `carry`: applied at every step while the object is held.
  - `none`: no correction, same harness (the control).
- **Grasp trace** (`grasp_trace.py`): for each step up to the grasp, records the yaw the policy *commands* relative to the object as it was when the policy looked (a prediction error), and how much the object itself moves or rotates (a disturbance).

### IC.2 Oracle compensation at release: an upper bound of +23 (insert peg) and +13 (sort shape)

| task | condition | privileged? | success | 95% CI | vs `none`: Δ (wins/losses, McNemar p) |
|---|---|---|---|---|---|
| insert peg | logged eval (`eval_rollouts.py`) | no | 59/100 | 49–68 | +2 (12/10, 0.83) |
| insert peg | `none` | no | 57/100 | 47–66 | – |
| insert peg | `release` | **yes** | **80/100** | 71–87 | **+23 (27/4, p = 3×10⁻⁵)** |
| insert peg | `carry` | **yes** | 64/100 | 54–73 | +7 (20/13, 0.30) |
| sort shape | logged eval (`eval_rollouts.py`) | no | 38/100 | 29–48 | −3 (9/12, 0.66) |
| sort shape | `none` | no | 41/100 | 32–51 | – |
| sort shape | `release` | **yes** | **54/100** | 44–63 | **+13 (17/4, p = 0.007)** |
| sort shape | `carry` | **yes** | 40/100 | 31–50 | −1 (9/10, 1.00) |

The `none` control reproduces the logged evaluation (not significantly different on either task; the small differences come from simulator nondeterminism). There were no planner errors in any condition.

**Insert peg:**
- The correction removes most jams. The arm stalls more than 5 mm above the commanded release pose in 21 episodes under `none` and 5 under `release`.
- The gain grows with the in-hand yaw error:

  | grasp yaw error (control) | n | `none` | `release` (privileged) | `carry` (privileged) |
  |---|---|---|---|---|
  | 0–3° | 24 | 18 | 18 | 18 |
  | 3–6° | 21 | 17 | 19 | 19 |
  | 6–10° | 17 | 10 | 13 | 13 |
  | 10–20° | 24 | 10 | 19 | 11 |
  | > 20° | 14 | 2 | 11 | 3 |

- 20 episodes still fail under `release`. In 7 of them the correction was below 3°, so the ring was already aligned; the rest fail despite the correction (5 still stall).
- **Correction size:** median |yaw correction| 6.2°; planar shift median 1.0 mm, max 4.6 mm.

**Sort shape, per shape** (n = 21 cube, 17 cylinder, 20 moon, 19 star, 23 prism); stalls and distances per shape and condition are in `results/compensation.md`):

| shape | `none` | `release` (privileged) | `carry` (privileged) |
|---|---|---|---|
| cube | 4 | 9 | 5 |
| cylinder | 12 | 14 | 14 |
| moon | 13 | 16 | 15 |
| star | 10 | 15 | 6 |
| triangular prism | 2 | 0 | 0 |

- **Star and cube gain most.** The star's grasp yaw error clusters at 24–27° (relative to the expert), and the correction fixes 5 of 9 star failures.
- **Cube and prism jam even after correction.** They stall in most episodes under both conditions (cube 16/21 under `release`, prism 23/23), about 13 mm above the commanded pose: the object sits on the rim of the hole. Failed cubes still end 6.9 mm (median) from the drop point under `release`, against 1.1 mm for successes. Because the in-hand offset is corrected, this remaining error is in the policy's **commanded release position**, not in the grasp.
- **The prism correction is probably wrong, not just insufficient.** Under `release` the prism ends *farther* from the drop point than without correction (median 12.5 vs 7.4 mm), and success drops from 2/23 to 0/23. The prism reference rests on 5 demos, and the expert holds the prism 10 mm off-centre, so the planar part of the correction is large (12–20 mm) and is probably not what the policy's release pose assumes. **The sort-shape upper bound is therefore conservative.**
- **Symmetry caveat.** The yaw is measured against one expert reference, modulo the object's symmetry. A grasp flipped by 180° about the gripper axis (the gripper is two-fold symmetric) shows up as a large "error" even when the policy releases it consistently. This is visible for the moon: 4 of 5 moon grasps more than 90° from the reference succeed without correction. The correction rotates to the nearest equivalent of the reference, which can be the wrong choice for flipped grasps (one moon loss, ep 34, with an 88° correction).

**`carry` is worse than `release` on both tasks** (insert peg 64 vs 80; sort shape 40 vs 54), even though it applies the same correction at the release step. A plausible cause, **not tested**: after a correction the policy sees the corrected gripper pose and partly follows it (through the images; the Copying test shows it does not read its own history rotation), so the next correction compounds with the policy's own response.

### IC.3 The grasp yaw error is a prediction error made at the pre-grasp step, then carried through

Insert peg, `none` (100 episodes with a held grasp and a release): the object's yaw in the gripper at release, decomposed.

| component | median |value| (deg) | 90th pct | share of variance of the release yaw |
|---|---|---|---|
| grasp aim (gripper vs object before the fingers close) | 6.7 | 21.4 | 1.13 |
| change while the fingers close | 0.3 | 0.6 | 0.00 |
| change during the carry | 0.3 | 1.7 | 0.01 |
| total, at release | 6.5 | 19.7 | 1.00 |

Sort shape gives the same picture: aim 13.9° median, closing 0.0°, carry 0.1°, Spearman(aim, release yaw) = 0.96. **The in-hand rotation is set by where the gripper is aimed, not by slip.**

The grasp trace then shows that this aim error is a prediction error, made before the grasp step:

| task | n grasped | commanded grasp yaw error, median [p90] | commanded pre-grasp yaw error, median | change pre-grasp → grasp, median | object rotation before the fingers close, median (max) | tip vs command, median |
|---|---|---|---|---|---|---|
| insert peg | 100 | 6.9° [21.0] | 7.0° | 0.9° | 0.00° (0.00) | 0.02° |
| sort shape (excl. cylinder) | 83 | 21.5° [64.1] | 22.4° | 0.7° | 0.00° (6.97) | 0.01° |
| – cube | 21 | 7.8° [10.1] | 7.5° | 0.4° | 0.00° (0.00) | 0.01° |
| – star | 19 | 24.1° [31.8] | 23.5° | 0.7° | 0.00° (6.97) | 0.01° |
| – prism | 23 | 36.0° [49.6] | 36.1° | 1.1° | 0.00° (0.00) | 0.01° |
| – moon | 20 | 53.7° [161.0] | 53.2° | 0.8° | 0.00° (6.01) | 0.01° |

(Sort-shape magnitudes include the gripper-flip ambiguity described in IC.2, especially for the moon. They are relative to one expert reference.)

- The object does not move before the fingers close: median 0.00°.
- The arm reaches the commanded yaw to 0.01–0.02°.
- The grasp yaw equals the **pre-grasp** yaw to within about 1°.

So the error is fixed at step 1, the pre-grasp pose, which is predicted from the initial view with the gripper far from the object. The grasp step does not correct it, even though the gripper is then directly above the object.

**Offline, the pre-grasp keyframe has the largest yaw error of any keyframe** (`offline_kf_yaw.py`: validation demos, teacher-forced history; error modulo the combined object and gripper symmetry, cylinder excluded). Median [90th pct]:

| model | insert peg kf0 (pre-grasp) | kf1 (grasp) | kf2 | kf3 | kf4 | sort shape kf0 (pre-grasp) | kf1 (grasp) | kf2 | kf3 |
|---|---|---|---|---|---|---|---|---|---|
| `released` | 7.2 [30.3] | 0.6 [1.5] | 0.9 [1.9] | 4.2 [10.0] | 0.9 [1.5] | 11.3 [19.3] | 0.7 [2.0] | 0.7 [1.6] | 5.3 [18.6] |
| `baseline_lr1e5` | 7.0 [26.1] | 0.7 [1.5] | 0.9 [1.9] | 3.4 [12.8] | 0.6 [1.6] | 10.9 [15.6] | 1.0 [1.8] | 0.9 [2.1] | 8.2 [16.0] |
| `both_lr1e5` (oracle regions) | 7.5 [22.7] | 0.9 [2.5] | 1.3 [2.4] | 3.6 [15.5] | 1.0 [2.8] | 13.9 [28.9] | 1.6 [3.8] | 1.3 [3.7] | 5.7 [14.5] |
| `c2f_lr1e5` | 9.7 [26.2] | 0.6 [1.5] | 0.7 [1.5] | 2.9 [10.7] | 0.6 [2.2] | 12.9 [38.1] | 1.0 [2.2] | 0.9 [1.9] | 7.0 [16.6] |

- In the demos, the pre-grasp and grasp keyframes have the same yaw: the change is a median of 0.08° (max 0.25°) on insert peg and 0.05° (max 0.30°) on sort shape.
- Offline, the grasp keyframe is evaluated with the *demonstrated* pre-grasp pose in the gripper history. Its error is therefore tiny (0.6–1.6°) whether the model re-estimates the yaw or just keeps the current gripper yaw.
- In closed loop the history holds the model's own pre-grasp pose, 7° off on insert peg, and the grasp keeps it (closed-loop change of 0.9°).
- So the grasp step behaves as if it copies the current gripper yaw rather than re-estimating it from the close-up view. This is the expected shortcut when the demos never change yaw between these keyframes.
- **Update: tested in the Copying test section.** The grasp does keep the pre-grasp yaw (slope about 1), but through the images, not the gripper history, which the model does not read (CT.1). The "history" wording above refers to the evaluation setup; the model sees the gripper's pose visually.
- The part-zoom (oracle) and c2f models do not reduce the pre-grasp error (7.5° and 9.7° vs 7.0° on insert peg). That fits the analysis: rounds 1–4 sharpened predictions at interaction keyframes, while the error that matters sits at the pre-grasp keyframe and is then kept.

### IC.4 What this changes, and proposed next runs

- **Correction to FA.4.** The failure analysis concluded "an imitation-learning gap, not a lack of visual precision". With these experiments the picture is more specific: the in-hand rotation that makes the ring jam comes from **an imprecise visual yaw estimate at the pre-grasp keyframe (7° median, 21° p90 on insert peg), which the grasp step does not revisit**. That is a perception error combined with an imitation shortcut that the demos make possible (copying the gripper yaw). It is not slip and not grasp dynamics. On sort shape a second, independent error remains: the commanded release position for the cube and prism is several mm off the hole even after the in-hand pose is corrected.
- **How much fixing it is worth.** Correcting the in-hand yaw and offset at release with oracle information raises insert peg from 57% to 80% and sort shape from 41% to 54% (both privileged). A non-oracle method that removed the grasp yaw error would recover up to roughly that much. It would not touch the remaining sort-shape release-position errors.

Proposed next runs, in order of cost:
1. **Done, see the Copying test (CT.1, CT.2).** **Direct test of the copying shortcut (no training, about 15 min).** Offline at the grasp keyframe, rotate the yaw of the gripper-history input by ±5°, ±10° and ±20°, and measure how much of the perturbation the predicted grasp yaw follows. A slope near 1 confirms copying; near 0 means the model re-estimates.
2. **Done, see DART fine-tune: no effect (the model did not fit the DART samples).** **Break the shortcut in training (non-oracle, about 1 day).** ~~Fine-tune `baseline_lr1e5` with yaw noise on the gripper-history input (or rotation dropout in the history).~~ Withdrawn: the model does not read the history rotation (CT.1). Instead, use DART-style demos whose pre-grasp pose has a random yaw offset while the grasp uses the true yaw, so the model must estimate the grasp yaw from the close-up view. Evaluate on the same 100 scenes and offline at kf0/kf1. This is the non-oracle counterpart of IC.2 on insert peg.
3. **Re-estimate near the object at test time (no training, about 1 h).** Run the policy a second time from the pre-grasp state and take the yaw it predicts there, rather than the first-view yaw. Run 1 shows the grasp keeps whatever yaw it sees (CT.2), so re-predicting from the pre-grasp state would keep the same error. This run is no longer useful.
4. **Sort-shape release position.** Cube and prism still miss the hole by several mm after correction. FA.5's perturbed-grasp demos and the stall-then-lift check remain relevant there. Fixing the prism reference (more demos, checking the off-centre grasp) would also tighten its upper bound.

## Failure analysis: why closed-loop episodes fail

Rounds 1–4 found that no method beats the released checkpoint, while offline single-step errors on held-out demos are small (0.3–0.6 cm, about 2° symmetry-aware). This section asks what actually goes wrong in the 41–62% of insert-peg and sort-shape episodes that fail. It uses **no new training**:
1. **Failure patterns in the existing rollout logs:** 8 models × 3 tasks × 100 scenes. The models are `released`, `released_part`, `baseline_lr2e5`, `both_lr2e5`, `baseline_lr1e5`, `both_lr1e5`, `c2f_lr1e5` and `c2f_lr1e5_1pass`.
2. **Release replays in the simulator:** `baseline_lr1e5` on the same 100 test scenes per task, with the same seeds as the evaluation. At the policy's first release, the replay records:
   - the predicted release pose;
   - the object's pose in the gripper frame;
   - the actual arm and object pose after the arm has moved to the release pose but **before the gripper opens**, together with whether the object touches its target;
   - the spoke and slot positions.

Raw tables: `results/failure_analysis.md`. Per-episode data: `results/diag/`. Scripts: `code/partzoom/fail_patterns.py`, `diag_inhand.py`, `diag_spokes_summary.py` and `diag_sorter_summary.py`, run by `code/partzoom/tmux/diag_spokes.sh`.

**Replay fidelity.** The replays reproduce the logged outcome in 85/100 (insert peg) and 88/100 (sort shape) scenes, with 56 vs 59 and 40 vs 38 successes. The mismatches are borderline scenes that flip with GPU-level numerical noise, as in the videos. Each replay is analysed with its own outcome.

### FA.1 What the failures look like in the rollout logs

| | insert peg | sort shape | slide block |
|---|---|---|---|
| failures per model (of 100) | 41–60 | 54–62 | 0–6 |
| failures that never grasp | 0 | 0 | – |
| failures that grasp, carry and release (one or more grasps) | all | all but 1 (of 466) | – |
| planner errors among failures, per model | 0–3 | 0–1 | 0 |
| successes reached after the demo length (i.e. after a retry), per model | 0–3 | 6–9 | 0–1 |
| failures whose last 6 predictions repeat the same pose ("stuck") | 4–6 | 53–61 | most |
| scenes failed by all 8 models / by none | 12 / 8 | 27 / 14 | 0 / 87 |

- **No failure is a missing step.** Every failing episode executes the demo's program: open, close (grasp), carry, open (release). The successful program `OCCCO` accounts for 397 of 403 insert-peg successes. Most failures continue as `OCCCOOOO…`: after the release the policy keeps predicting poses with an open gripper, and the task never completes.
- **There is almost no recovery.** Re-grasps do occur on insert peg (10–37 failures per model have two or more grasps), but they nearly never succeed: 0–3 successes per model come after the demo length. On sort shape the policy releases and then re-predicts the same final pose for the rest of the episode (stuck, 53–61 of 54–62 failures). That is the behaviour a cloned policy would show: the demos contain no failed attempts, and none demonstrates a retry.
- **The hard scenes are the same for all models.** On sort shape, 27 scenes fail for all 8 models. Per shape (pooled over models): triangular prism 96% failure, cube 83%, star 53%, moon 26%, cylinder 21%. On insert peg 12 scenes fail for all 8 models.

### FA.2 Insert peg: the ring jams on the spoke because it is rotated in the gripper

From `results/failure_analysis.md` §2; medians; p-values are two-sided Mann-Whitney, success vs failure:

| | success (56) | failure (44) | p |
|---|---|---|---|
| predicted release position: xy distance to the **target** spoke | 2.0 mm | 1.9 mm | 0.57 |
| predicted release height above the spoke origin | 47.4 mm | 47.5 mm | 0.22 |
| released over a **wrong** spoke | 0 | 4 | |
| arm stops above its commanded release height (gripper still closed) | 0.9 mm | **7.8 mm** | 4×10⁻¹¹ |
| ring touching the target spoke before the gripper opens | 71% | 86% | |
| ring tilt before the gripper opens | 1.1° | 8.2° | 0.002 |
| ring in-hand planar offset from the gripper centre | 1.0 mm | 1.1 mm | 0.68 |
| ring **in-hand yaw** deviation from the successful-grasp mean (mod 90°) | 3.6° | **13.3°** | 2×10⁻⁶ |

Success by in-hand yaw deviation (same 100 replays):

| in-hand yaw deviation | 0–3° | 3–6° | 6–10° | 10–20° | 20–45° |
|---|---|---|---|---|---|
| scenes | 29 | 16 | 16 | 26 | 13 |
| success | **86%** | 62% | 56% | 38% | **15%** |
| arm stops above commanded height (median) | 0.8 mm | 4.0 mm | 5.2 mm | 6.7 mm | 9.7 mm |

- **The policy goes to the right place.** In failures, the predicted release pose is as close to the correct spoke as in successes: about 2 mm in xy, at the same height. Only 4 of 44 failures go to a wrong spoke. Insert-peg failures are therefore not a target-localisation or language-grounding problem. Earlier, from final ring positions, we suspected one (rings ending 5–30 cm from the target, worst on some target colours). Those positions are where the ring came to rest after falling off the spoke, not where it was released. The 100-scene replays show no colour effect on aim: the median release error is 1–3.5 mm for every colour. Per-colour success still varies (white 0/6), but with 2–9 scenes per colour that is not interpretable.
- **What differs is how the ring sits in the gripper.** The square ring only slides onto the square spoke when the two are aligned. Failures hold the ring rotated by a median of 13° relative to successful grasps. The arm then executes the demo-like gripper pose without correcting for that rotation. The misaligned ring lands on top of the spoke and stops the arm: in 42 of 44 failures the arm stalls more than 5 mm above the commanded pose, and the ring tilts. When the gripper opens, the ring falls onto the base. Success falls steadily with the in-hand yaw (86% → 15%), and the stall height grows with it (Spearman ρ = 0.53, p = 1×10⁻⁸). Scenes where the arm does not stall succeed 96% of the time (44/46); scenes where it stalls succeed 22% of the time (12/54).
- **Where the rotation comes from is not separated here.** It is set during the grasp: either the predicted grasp yaw was off, or the ring rotated as the fingers closed. The replay records the ring only at the release, so it cannot tell these two apart.

### FA.3 Sort shape: the shape lands off the slot because of how it sits in the gripper

From `results/failure_analysis.md` §3; medians. "Jammed" means the arm stopped more than 5 mm above the commanded release pose because the shape hit the sorter.

| | success (40) | failure (60) |
|---|---|---|
| shape not in the gripper at release (failed grasp or dropped) | 0 | **11** |
| held and **jammed** on the sorter | 3 | **38** |
| held, not jammed (released off the slot, or a pose the slot does not accept) | 37 | 11 |

| held objects | success (40) | failure (49) | p |
|---|---|---|---|
| predicted gripper xy to the slot point | 3.0 mm | 3.4 mm | |
| shape-centre xy to the slot point before the gripper opens | 3.8 mm | 7.0 mm | 0.002 |
| in-hand planar offset of the shape from the gripper centre | 2.9 mm | 5.3 mm | 0.026 |
| arm stops above commanded height | 0.5 mm | **12.9 mm** | 2×10⁻⁷ |

| shape | scenes | success | failures: jammed / not held / other |
|---|---|---|---|
| triangular prism | 23 | 1 (4%) | 20 / 2 / 0 |
| cube | 21 | 5 (24%) | 16 / 0 / 0 |
| star | 19 | 9 (47%) | 1 / 4 / 5 |
| cylinder | 17 | 11 (65%) | 1 / 2 / 3 |
| moon | 20 | 14 (70%) | 0 / 3 / 3 |

- **The policy aims the gripper equally well in successes and failures** (3.0 vs 3.4 mm from the slot point). The object is offset in the gripper and the policy does not shift the gripper to cancel that offset. The mean cosine between the in-hand offset and the gripper's offset from the slot is −0.05, against −1 for full compensation. So the shape itself ends up off the slot.
- **The prism and the cube, the two shapes with tight slots, fail almost entirely by jamming:** 36 of their 38 failures. The prism sits 6.8 mm off the gripper centre (median), against 1.5–4.3 mm for cube, cylinder and moon. The cube is centred (1.5 mm) but jams anyway, which suggests yaw misalignment in its square slot, as on insert peg. In-hand yaw for sort shape is not calibrated against the slot orientation here, so this is not measured.
- **Failed grasps are a minority:** 11 of 60 failures, mostly star and moon. These two shapes are the most forgiving at the slot, and their failures mix dropped objects with non-jammed misses.
- One caveat: the "slot point" is RLBench's drop-point dummy. It is not the slot centre for every shape: successful moons release 6–12 mm from it.

### FA.4 What this means

- **Is it an imitation-learning problem? Mostly yes.** In failed episodes the policy does what the demos did: it places the *gripper* where the demonstrations placed it relative to the target, to within 2–3 mm. That only works when the object sits in the gripper exactly as in the demos. The scripted demos almost always grasp the same way, so the pose they demonstrate never depends on how the object is held. When the policy's own grasp leaves the ring rotated by 10–20°, or the prism offset by 7 mm, nothing in the training data shows how to compensate. When the object then jams, nothing shows how to recover (FA.1). This is covariate shift: closed-loop grasps put the policy in states the demos do not cover.
- **This explains the round 1–4 null results.** Part sampling, part zoom and c2f all make single-step predictions on demo-like states more precise. But in failed episodes the predicted pose is already about as good as in successful ones (FA.2, FA.3), so more precise predictions of the same demo-like pose cannot help.
- **Will better visual features help? Generic ones, no.** Perception matters in two specific places:
  - **The in-hand object pose.** The policy would need to see how the ring or shape sits in the gripper. It would also need training data in which the release pose depends on that, which the current demos do not contain.
  - **The grasp itself.** If the in-hand rotation comes from an imprecise grasp yaw rather than from slip, a more precise grasp would reduce it.
- **Update (In-hand compensation section):** runs 1 and 2 below were done. The in-hand rotation does come from the grasp yaw, which is predicted at the pre-grasp step and not revised at the grasp. So the "not a lack of visual precision" reading above is too strong: the root cause is a specific visual estimate, the pre-grasp yaw, combined with an imitation shortcut.

### FA.5 Proposed next runs

In order of cost and how much each one decides:
1. **Done, see In-hand compensation (IC.2).** **Upper bound for in-hand compensation (privileged, no training, about 1 h).** At the release step, correct the commanded pose by the measured deviation of the object from its demo-typical in-hand pose. This is oracle information. Evaluate `baseline_lr1e5` on the same 100 scenes per task. If success rises substantially, compensation is the right target. If it does not, the jam has another cause.
2. **Done, see IC.3.** **Grasp yaw error vs slip (no training, about 30 min).** Record the ring's in-hand pose just after the fingers close, and the predicted grasp yaw relative to the ring. This decides whether better grasp perception (a visual fix) or a compensating release (a data or action fix) is needed.
3. **Perturbed-grasp demonstrations (new data and fine-tune, about 1 day).** Generate demos in which the grasp has a random yaw and position offset, and the release pose is computed from the *object's* target pose and the actual in-hand transform. Fine-tune with the `baseline_lr1e5` recipe and evaluate on 100 scenes. This is the non-oracle version of fix 1, and it teaches compensation.
4. **Recovery demonstrations (about 1–2 days).** Demos that start from a jammed or dropped state, then lift, re-grasp and retry. These target the near-zero recovery rate.
5. **A cheap closed-loop check (no training):** if the arm stalls short of the commanded release pose, lift and re-predict instead of opening. This measures how much simply avoiding the jammed release is worth.

## Round 4: symmetry-aware rotation and coarse-to-fine zoom (no oracle)

Round 3 found that part sampling and part zoom with oracle regions tie with 3D Diffuser Actor. Round 4 tested two ideas that came out of it.
1. **Is rotation really the bottleneck?** Rounds 2–3 suspected that rotation error, especially gripper yaw on insert peg, was what the zoom models' better positions could not fix. The plain quaternion metric, however, counts physically equivalent orientations as errors. `code/partzoom/sym_rot.py` re-scores the held-out offline predictions modulo those symmetries.
2. **Can zoom work without oracle regions?** A new method, coarse-to-fine zoom (`c2f_lr1e5`), places its crops using only the current gripper pose and the model's own prediction. **It uses no oracle information at training or test time**, apart from the ground-truth next keypose that every model is trained on as its target.

The scripts are `code/partzoom/tmux/r4_sym.sh`, `r4_train.sh`, `r4_eval.sh` and `r4_final.sh`.

### R4.1 Symmetry-aware rotation error (offline)

The raw error is the geodesic angle between the predicted and the demonstrated gripper rotation. The symmetry-aware error is the minimum of that angle over all physically equivalent demonstrated orientations: rotations about the world vertical axis by the object's symmetry (square ring and cube 4-fold, triangular prism 3-fold, star 5-fold, cylinder continuous, approximated as 72-fold; moon none; slide block none), each combined with the parallel gripper's 180° symmetry about its own approach axis. Same validation keyframes as §5 (60 episodes × 2 seeds, 520 predictions per model; interaction keyframes are `kf ≥ T/2`, 306 per model).

The five models were re-run offline for this analysis because the original offline files did not store raw poses (`results/offline_sym/`). The raw-error columns therefore match `tables.md` to within 0.1°, not exactly (new diffusion samples). The `c2f` rows in `tables.md` come from these same files.

Pooled over the three tasks, from `results/rotation_symmetry.md` (mean; "median" and the threshold columns use the symmetry-aware error):

| model | all kf: raw → **sym** (°) | interaction kf: raw → **sym** (°) | interaction kf, sym median (°) | interaction kf sym > 10° | interaction kf sym > 20° | insert peg, interaction kf: raw → sym (°) | sort shape, interaction kf: raw → sym (°) |
|---|---|---|---|---|---|---|---|
| `released` | 16.1 → **3.4** | 2.4 → **2.4** | 0.9 | 5% | 1% | 2.3 → 2.3 | 3.6 → 3.4 |
| `baseline_lr1e5` | 14.8 → **3.3** | 2.7 → **2.5** | 1.1 | 7% | 1% | 2.7 → 2.2 | 3.7 → 3.6 |
| `both_lr1e5` (oracle) | 15.2 → **3.9** | 4.0 → **2.8** | 1.4 | 7% | 1% | 5.5 → 2.9 | 4.2 → 3.8 |
| `c2f_lr1e5_1pass` (no oracle) | 15.4 → **3.6** | 2.4 → **2.3** | 1.0 | 4% | 1% | 1.9 → 1.9 | 3.7 → 3.5 |
| `c2f_lr1e5` (no oracle) | 15.6 → **3.5** | 2.6 → **2.2** | 1.0 | 4% | 1% | 3.0 → 1.9 | 3.4 → 3.2 |

Slide block is unaffected (0.6–0.9° interaction-keyframe error, raw and symmetry-aware alike, for every model). Per-task rows for all keyframes are in `rotation_symmetry.md`.

What this implies:
- **The 14–17° all-keyframe rotation errors were a metric artefact.** Taking symmetry into account brings them down to 3.3–3.9° for every model. This confirms the explanation offered in §5: the errors sat almost entirely on the grasp keyframe, where the ring and shapes can be picked up in several equivalent orientations.
- **On held-out demo states, rotation accuracy is already good.** At interaction keyframes (place, insert, push) the symmetry-aware mean is 2.2–2.8°, the median is about 1°, and pooled at most 1% of predictions are more than 20° off (0% on insert peg for every model). Sort shape has the largest residual: 7–12% of its interaction keyframes are more than 10° off, against 2–8% on insert peg.
- **The zoom models' rotation "deficit" on insert peg mostly disappears.** For `both_lr1e5` the insert-peg interaction error falls from 5.5° to 2.9°, against 2.2° for `baseline_lr1e5`. Part of the round-3 deficit consisted of symmetric-equivalent orientations. A 0.7° gap remains, and the median is 1.5° vs 1.2° (`rotation_symmetry.md`). That gap is too small to explain the 17-point closed-loop drop with any confidence.
- **So, is rotation the bottleneck? Not in teacher-forced, single-step predictions.** Position errors there are 0.3–0.6 cm and rotation errors about 2°, yet 41–62% of insert-peg and sort-shape episodes fail, depending on model and task (100 scenes). The failures most likely arise in closed loop, from states the demos do not cover or from compounding errors, or from tolerances tighter than these average errors suggest. The large yaw errors seen by hand in closed-loop failures (§8) would be consistent with that. This analysis does not measure closed-loop rotation, so it does not rule rotation out there.

### R4.2 The coarse-to-fine model

- **Crops.** Two 128-px crop regions per camera, each a cube with a 6 cm half-width (`c2f_half = 0.06`): one around the current gripper position and one around a *target* point. This gives 2 regions × 4 cameras = 2048 fine tokens.
  - In training the target is the ground-truth next keypose plus 2 cm Gaussian noise per axis. 25% of the time the gripper position is used instead, so the model also sees the first-pass setting.
  - At inference, pass 1 centres both crops on the gripper. Pass 2 moves the target crop to pass 1's predicted keypose and predicts again, and pass 2's output is executed. `c2f_lr1e5_1pass` is the **same checkpoint**, executing pass 1's output.
- **Gated fine cross-attention.** The coarse path is unchanged: upstream FPS over the coarse tokens and the full 4096-token cross-attention. The fine tokens go through a separate cross-attention in the prediction head, initialised as a copy of the pretrained one, and are blended in as `h + tanh(g) · (fine − h)` with a per-channel gate `g` initialised to zero. At initialisation the model is therefore exactly the released one. This was checked before training; no log of that check is in this folder.
- **Training.** The recipe is matched to `baseline_lr1e5`: lr 1e-5, 4000 iterations, batch 4, same data. According to `hparams.json`, the only differences are the c2f settings and lr 1e-4 for the new parameters (`fine_level_embed`, `fine_cross_attn`, `fine_gate`). `baseline_lr1e5` also loads regions (`use_regions 1`), but FPS ignores them. Training took 2 h 47 min on the T4. The delta checkpoint `checkpoints/c2f_lr1e5/weights_delta.pth` was checked to rebuild `last.pth` bit for bit.
- **Evaluation.** 100 test scenes per task (episodes 0–99, the same scenes as round 3), max 12 steps, as in §1. All 600 episodes completed, with 100 unique episodes per task and model.

### R4.3 Success rate on 100 scenes per task

From `results/tables_100scenes.md`; success % (successes/episodes) [Wilson 95% CI].

| variant | oracle info? | insert peg | sort shape | slide block | pooled (300) |
|---|---|---|---|---|---|
| `released` (no fine-tuning) | no | 51 (51/100) [41–61] | 40 (40/100) [31–50] | 98 (98/100) [93–99] | 63 (189/300) [57–68] |
| `baseline_lr1e5` (matched baseline) | no | **59** (59/100) [49–68] | 38 (38/100) [29–48] | 97 (97/100) [92–99] | **65** (194/300) [59–70] |
| `both_lr1e5` | **yes** (part boxes) | 42 (42/100) [33–52] | **45** (45/100) [36–55] | **98** (98/100) [93–99] | 62 (185/300) [56–67] |
| `c2f_lr1e5` (2 passes) | no | 57 (57/100) [47–66] | 41 (41/100) [32–51] | 96 (96/100) [90–98] | **65** (194/300) [59–70] |
| `c2f_lr1e5_1pass` | no | 50 (50/100) [40–60] | 44 (44/100) [35–54] | 94 (94/100) [88–97] | 63 (188/300) [57–68] |

**By episode half** (computed from the rollout files; pooled successes out of 150):

| variant | episodes 0–49 (main tables) | episodes 50–99 | episodes 0–99 |
|---|---|---|---|
| `baseline_lr1e5` | 65% (97) | 65% (97) | 65% (194/300) |
| `c2f_lr1e5` | 60% (90) | 69% (104) | 65% (194/300) |
| `c2f_lr1e5_1pass` | 65% (97) | 61% (91) | 63% (188/300) |

The halves disagree again. On the main 50-scene set, 2-pass c2f is 7 episodes behind its baseline and the 1-pass version ties it. On episodes 50–99, 2-pass c2f is 7 ahead. Only the 300-episode numbers should be read.

**Paired tests** (exact two-sided McNemar on the same 100 scenes per task, `tables_100scenes.md`; Δ in points, w/l = wins/losses):

| variant | reference | insert peg Δ (w/l, p) | sort shape Δ (w/l, p) | slide block Δ (w/l, p) | **pooled Δ (w/l, p)** |
|---|---|---|---|---|---|
| `c2f_lr1e5` | `baseline_lr1e5` (matched) | −2.0 (14/16, 0.856) | +3.0 (13/10, 0.678) | −1.0 (1/2, 1.000) | **0.0** (28/28, 1.000) |
| `c2f_lr1e5_1pass` | `baseline_lr1e5` (matched) | −9.0 (10/19, 0.136) | +6.0 (15/9, 0.307) | −3.0 (2/5, 0.453) | **−2.0** (27/33, 0.519) |
| `c2f_lr1e5` | `c2f_lr1e5_1pass` (2nd pass) | +7.0 (16/9, 0.230) | −3.0 (6/9, 0.607) | +2.0 (4/2, 0.688) | **+2.0** (26/20, 0.461) |
| `c2f_lr1e5` | `released` | +6.0 (21/15, 0.405) | +1.0 (9/8, 1.000) | −2.0 (1/3, 0.625) | **+1.7** (31/26, 0.597) |
| `c2f_lr1e5` | `both_lr1e5` (oracle) | +15.0 (29/14, 0.032 †) | −4.0 (8/12, 0.503) | −2.0 (2/4, 0.688) | **+3.0** (39/30, 0.336) |

† Round 4 adds 20 tests (5 comparisons × 3 tasks + pooled), bringing `tables_100scenes.md` to 56. The one nominal p < 0.05 among the 20 is c2f vs the *oracle* `both_lr1e5` on insert peg (p = 0.032). It does not survive Holm over the 20 round-4 tests (adjusted p = 0.64). It reflects `both_lr1e5`'s known insert-peg weakness (R3.2), not a gain of c2f over the FPS baseline: c2f is −2 against `baseline_lr1e5` on insert peg.

The main 50-scene tables (`tables.md`, §2) also list c2f against the lr 1e-4 `baseline`: +8.7 (p = 0.029) for 2 passes and +13.3 (p < 0.001) for 1 pass. **Those are not matched comparisons** (lr 1e-4 vs lr 1e-5). The lr 1e-5 FPS baseline itself is +13.3 over that baseline (p = 0.003), so these numbers say nothing about the method.

### R4.4 Offline position and rotation errors

Val set, 520 keyframe predictions per model (`tables.md`, offline section; rotation here is the raw metric, see R4.1 for the symmetry-aware version):

| variant | oracle info? | pos err cm (all kf) | rot err ° (all kf) | pos err cm (interaction kf) | rot err ° (interaction kf) | insert-peg pos err cm (interaction kf) | pos < 1 cm | gripper acc |
|---|---|---|---|---|---|---|---|---|
| `released` | no | 0.44 | 16.1 | 0.58 | 2.4 | 0.71 | 96% | 99% |
| `baseline_lr1e5` | no | 0.32 | 14.8 | 0.40 | 2.7 | 0.54 | 97% | 99% |
| `both_lr1e5` | yes | 0.29 | 15.2 | 0.33 | 4.0 | **0.27** | 96% | 99% |
| `c2f_lr1e5` | no | **0.28** | 15.6 | **0.33** | 2.6 | 0.44 | 97% | 99% |
| `c2f_lr1e5_1pass` | no | **0.28** | 15.4 | **0.33** | 2.4 | 0.44 | 97% | 99% |

Paired bootstrap differences in position error (cm, 95% CI over val episodes; `tables_extra.md`; `*` = CI excludes 0):

| variant − reference | all keyframes | interaction keyframes |
|---|---|---|
| `c2f_lr1e5` − `baseline_lr1e5` | −0.04 [−0.13, +0.05] | −0.07 [−0.21, +0.08] |
| `c2f_lr1e5_1pass` − `baseline_lr1e5` | −0.04 [−0.13, +0.05] | −0.07 [−0.22, +0.08] |
| `c2f_lr1e5` − `c2f_lr1e5_1pass` | −0.00 [−0.01, +0.01] | +0.00 [−0.01, +0.01] |
| `c2f_lr1e5` − `released` | **−0.15 [−0.33, −0.03]** * | **−0.25 [−0.55, −0.04]** * |
| `c2f_lr1e5` − `both_lr1e5` | −0.00 [−0.07, +0.10] | +0.00 [−0.10, +0.19] |

Training-time validation at the final iteration (`tables.md`, val): `c2f_lr1e5` 3.0 mm final-keypose error (97.7% < 1 cm), against 5.0 mm (94.9%) for `baseline_lr1e5` and 2.7 mm (97.8%) for `both_lr1e5`.

How to read these:
- **Pooled, c2f is as accurate offline as the oracle part-zoom model** (0.28 / 0.33 cm vs 0.29 / 0.33 cm), without using part boxes. On insert-peg interaction keyframes the oracle model is still better (0.27 vs 0.44 cm).
- **Against its matched baseline the gain is small and not significant** (−0.04 / −0.07 cm, CIs include 0). It is the same size as `both_lr1e5`'s gain over that baseline (R3.3), and like that gain it does not show up in closed loop.
- **The second pass does nothing measurable offline.** Its position error is identical to the first pass's to within ±0.01 cm. Per keyframe, the 2-pass and 1-pass predicted positions differ by a median of 0.05 cm (mean 0.08, 90th percentile 0.19), against a mean of 0.23 cm between `c2f_lr1e5` and `baseline_lr1e5` (computed from `results/offline_sym/`).
- **The fine path is nearly closed.** In the final checkpoint, |tanh(g)| averages 0.0037 over the 120 gate channels (maximum 0.020; read from `checkpoints/c2f_lr1e5`). The gate started at 0 and its parameters were trained at lr 1e-4 for 4000 iterations, yet it stayed within 2% of closed. That fits the near-identical 1-pass and 2-pass predictions. It also means the small offline difference from `baseline_lr1e5` cannot be attributed to the fine tokens: the rest of the network was trained separately, and with one seed per variant, run-to-run variation of that size is not measured. An evaluation with the gate forced to 0 would settle this; it was not run.
- Crop statistics in the rollouts (last pass, averaged over steps): 2048 fine tokens, 78% of crop pixels valid, 2.0× mean magnification (1-pass: 81%, 1.95×).

### R4.5 Inference cost

Each c2f pass is a full 100-step denoising with its own crop encoding, so 2 passes cost about twice as much per step. **No clean benchmark was run for c2f.** The only timings are the per-step wall-clock times logged during the rollouts (`infer_time_mean`, computed from the rollout files). The two c2f evaluations shared the T4 with each other, so only overlapping periods can be compared:

| run | conditions | s/step |
|---|---|---|
| `c2f_lr1e5_1pass`, all tasks | sharing the GPU with the 2-pass eval throughout | 3.42 / 3.20 / 3.15 (peg / shape / block) |
| `c2f_lr1e5`, insert peg | sharing the GPU with the 1-pass eval throughout | **6.51** |
| `c2f_lr1e5`, slide block | alone on the GPU (after the 1-pass eval finished) | 3.88 |

- **On insert peg, where both runs shared the GPU the whole time, 2 passes take 1.9× as long as 1 pass** (6.51 vs 3.42 s/step).
- Alone on the GPU, 2-pass c2f ran at 3.88 s/step. For comparison, the clean FPS benchmark is 1.86 s/step (§9), a ratio of 2.1×, though the conditions differ: rollout vs benchmark, and different weights and tasks.
- Mean steps per episode are unchanged (`tables.md`, fail section: 5.00 / 5.10 / 3.11 steps to success), so the cost per episode also roughly doubles.

### R4.6 Conclusion

- **Symmetry-aware rotation:** the alarming 15° rotation errors were a metric artefact. Single-step rotation on held-out demo states is accurate (about 2° mean, 1° median at interaction keyframes) for every model, and the oracle zoom models' insert-peg rotation deficit shrinks to 0.7°. Offline single-step rotation is therefore not the bottleneck. Whatever makes 41–62% of insert-peg and sort-shape episodes fail is not visible in these offline metrics, and most likely arises in closed loop.
- **Coarse-to-fine zoom without oracle regions:** it ties its matched baseline exactly on 300 paired episodes (194 vs 194, 28/28), ties the released checkpoint (+1.7, p = 0.60), and the second pass adds nothing significant (+2.0, p = 0.46) at about twice the inference time. Offline it matches the oracle part-zoom model's pooled accuracy, but not its insert-peg accuracy. It also does not suffer that model's insert-peg drop.
- The main reason it neither helps nor hurts is probably that **the model learned to almost ignore the fine tokens**: the gate stayed below 0.02. As trained here, c2f is effectively `baseline_lr1e5`. This round therefore does not show that non-oracle zoom cannot help. It shows that this gated design, trained with this recipe, did not learn to use the zoom.
- Taken together with rounds 1–3, nothing tested so far, with or without oracle information, beats the released checkpoint or a gently fine-tuned FPS baseline in closed loop on these three tasks.

## Round 3: 100 test scenes and lr 1e-5

Round 3 tested two things.
1. **More test scenes, for tighter confidence intervals.** `released`, `released_part`, `baseline_lr2e5` and `both_lr2e5` were also run on test episodes 50–99, giving 100 scenes per task (300 episodes per variant).
   - **Episodes 0–49 are shared between the 50-scene and 100-scene results.** They are the same scenes *and the same rollouts*: round 2's episodes were kept, and only episodes 50–99 were added. So the two sets of results are not independent; the 100-scene numbers contain the 50-scene ones.
   - Episodes 50–99 come from the same test seed set (`data/seeds/test`, 100 seeds per task; DATASET.md).
2. **A gentler fine-tune.** A new matched pair at lr 1e-5: `baseline_lr1e5` (FPS) and `both_lr1e5` (part sampling + part zoom). The recipe is otherwise identical to the lr 2e-5 pair: according to `hparams.json`, only the learning rate (and, within the pair, the token mode and zoom) differ. Both were evaluated closed-loop on all 100 scenes and offline on the val set.

The protocol is unchanged (§1). The scripts are `code/partzoom/tmux/r3_train.sh`, `r3_eval.sh` and `r3_final.sh`.

### R3.1 Success rate on 100 scenes per task

Values are success % (successes/episodes) [Wilson 95% CI], from `results/tables_100scenes.md`.

| variant | insert peg | sort shape | slide block | pooled (300) |
|---|---|---|---|---|
| `released` (no fine-tuning) | 51 (51/100) [41–61] | 40 (40/100) [31–50] | 98 (98/100) [93–99] | 63 (189/300) [57–68] |
| `released_part` (zero-shot) | 51 (51/100) [41–61] | 39 (39/100) [30–49] | **100** (100/100) [96–100] | 63 (190/300) [58–69] |
| `baseline_lr2e5` | 53 (53/100) [43–62] | 41 (41/100) [32–51] | 95 (95/100) [89–98] | 63 (189/300) [57–68] |
| `both_lr2e5` | 40 (40/100) [31–50] | **46** (46/100) [37–56] | 98 (98/100) [93–99] | 61 (184/300) [56–67] |
| `baseline_lr1e5` | **59** (59/100) [49–68] | 38 (38/100) [29–48] | 97 (97/100) [92–99] | **65** (194/300) [59–70] |
| `both_lr1e5` | 42 (42/100) [33–52] | 45 (45/100) [36–55] | 98 (98/100) [93–99] | 62 (185/300) [56–67] |

The pooled 95% CIs are now about 11 points wide (e.g. 57–68), compared with about 15 at 150 episodes (57–72 for `released`). All six pooled estimates lie between 61% and 65%, and their CIs overlap almost completely.

**By episode half.** Pooled success, successes/150 (the 50–99 column is the 100-scene count minus the 50-scene count):

| variant | episodes 0–49 (main tables) | episodes 50–99 (new) | episodes 0–99 |
|---|---|---|---|
| `released` | 65% (98) | 61% (91) | 63% (189/300) |
| `released_part` | 62% (93) | 65% (97) | 63% (190/300) |
| `baseline_lr2e5` | 61% (92) | 65% (97) | 63% (189/300) |
| `both_lr2e5` | 63% (95) | 59% (89) | 61% (184/300) |
| `baseline_lr1e5` | 65% (97) | 65% (97) | 65% (194/300) |
| `both_lr1e5` | 61% (92) | 62% (93) | 62% (185/300) |

The ranking changes between halves. On episodes 0–49 the released checkpoint was the best of these six, and on episodes 50–99 it is the second worst. That is what to expect when the true differences are a few points and each half has only 150 episodes. It is also why round 2's 2-to-4-point gaps did not replicate.

### R3.2 Paired tests on 100 scenes

Exact two-sided McNemar on the same 100 scenes per task, from `results/tables_100scenes.md`. Δ is in success-rate points, w/l are wins/losses, and p is the McNemar p-value.

**Against the released checkpoint**

| variant | insert peg Δ (w/l, p) | sort shape Δ (w/l, p) | slide block Δ (w/l, p) | **pooled Δ (w/l, p)** |
|---|---|---|---|---|
| `released_part` (zero-shot) | 0.0 (10/10, 1.000) | −1.0 (8/9, 1.000) | +2.0 (2/0, 0.500) | **+0.3** (20/19, 1.000) |
| `baseline_lr2e5` | +2.0 (15/13, 0.851) | +1.0 (12/11, 1.000) | −3.0 (1/4, 0.375) | **0.0** (28/28, 1.000) |
| `both_lr2e5` | −11.0 (15/26, 0.117) | +6.0 (17/11, 0.345) | 0.0 (2/2, 1.000) | **−1.7** (34/39, 0.640) |
| `baseline_lr1e5` | +8.0 (22/14, 0.243) | −2.0 (9/11, 0.824) | −1.0 (1/2, 1.000) | **+1.7** (32/27, 0.603) |
| `both_lr1e5` | −9.0 (17/26, 0.222) | +5.0 (13/8, 0.383) | 0.0 (2/2, 1.000) | **−1.3** (32/36, 0.716) |

**Matched pairs: method vs its own baseline**

| variant | reference | insert peg Δ (w/l, p) | sort shape Δ (w/l, p) | slide block Δ (w/l, p) | **pooled Δ (w/l, p)** |
|---|---|---|---|---|---|
| `both_lr2e5` | `baseline_lr2e5` | −13.0 (14/27, 0.060) | +5.0 (16/11, 0.442) | +3.0 (5/2, 0.453) | **−1.7** (35/40, 0.644) |
| `both_lr1e5` | `baseline_lr1e5` | −17.0 (11/28, 0.009 †) | +7.0 (15/8, 0.210) | +1.0 (3/2, 1.000) | **−3.0** (29/38, 0.328) |

**Learning rate: lr 1e-5 vs lr 2e-5**

| variant | reference | insert peg Δ (w/l, p) | sort shape Δ (w/l, p) | slide block Δ (w/l, p) | **pooled Δ (w/l, p)** |
|---|---|---|---|---|---|
| `baseline_lr1e5` | `baseline_lr2e5` | +6.0 (17/11, 0.345) | −3.0 (10/13, 0.678) | +2.0 (5/3, 0.727) | **+1.7** (32/27, 0.603) |
| `both_lr1e5` | `both_lr2e5` | +2.0 (16/14, 0.856) | −1.0 (12/13, 1.000) | 0.0 (1/1, 1.000) | **+0.3** (29/28, 1.000) |

**Multiple comparisons.** `tables_100scenes.md` contains 36 tests (9 comparisons × 3 tasks + pooled). Even if no true differences existed, about 1.8 of them would be expected to reach p < 0.05. Exactly one does (†): `both_lr1e5` vs `baseline_lr1e5` on insert peg, p = 0.009. It does not survive Bonferroni over the 36 tests (threshold 0.0014), nor Holm over the 8 matched-pair tests (adjusted p = 0.076). On its own it is therefore not conclusive. It is worth reporting because the effect is consistent:
- the lr 2e-5 pair shows the same sign (−13, p = 0.060);
- both pairs are negative on insert peg in both halves of the test set: lr 1e-5 −16 (episodes 0–49) and −18 (50–99); lr 2e-5 −6 and −20.

**Answers to the two round-3 questions.**
- *Does any configuration beat the released checkpoint with more test scenes?* No. The largest pooled difference is +1.7 points (`baseline_lr1e5`, p = 0.60).
- *Do the methods beat their matched baseline with more test scenes?* No. Pooled they are −1.7 (p = 0.64) and −3.0 (p = 0.33). The doubled test set made the estimate more precise, and the more precise estimate is near zero or slightly negative.
- *Does a gentler fine-tune help?* Not measurably. lr 1e-5 vs lr 2e-5 is +1.7 (p = 0.60) for the baseline and +0.3 (p = 1.00) for the method.

### R3.3 The lr 1e-5 pair on the 50-scene main test set

These rows are also in the main tables (§2, §5, §8).

| variant | insert peg | sort shape | slide block | pooled (150) | mean of tasks |
|---|---|---|---|---|---|
| `released` (reference) | 56 (28/50) [42–69] | 44 (22/50) [31–58] | 96 (48/50) [87–99] | 65 (98/150) [57–72] | 65.3 |
| `baseline_lr1e5` | 56 (28/50) [42–69] | 44 (22/50) [31–58] | 94 (47/50) [84–98] | 65 (97/150) [57–72] | 64.7 |
| `both_lr1e5` | 40 (20/50) [28–54] | 46 (23/50) [33–60] | 98 (49/50) [90–100] | 61 (92/150) [53–69] | 61.3 |

Paired on the 50 scenes (`tables.md` and `tables_extra.md`):

| variant | reference | insert peg Δ (w/l, p) | sort shape Δ (w/l, p) | slide block Δ (w/l, p) | **pooled Δ (w/l, p)** |
|---|---|---|---|---|---|
| `both_lr1e5` | `baseline_lr1e5` | −16.0 (6/14, 0.115) | +2.0 (4/3, 1.000) | +4.0 (3/1, 0.625) | **−3.3** (13/18, 0.473) |
| `baseline_lr1e5` | `released` | 0.0 (9/9, 1.000) | 0.0 (4/4, 1.000) | −2.0 (1/2, 1.000) | **−0.7** (14/15, 1.000) |
| `both_lr1e5` | `released` | −16.0 (5/13, 0.096) | +2.0 (5/4, 1.000) | +2.0 (2/1, 1.000) | **−4.0** (12/18, 0.362) |
| `baseline_lr1e5` | `baseline_lr2e5` | +8.0 (11/7, 0.481) | +2.0 (7/6, 1.000) | 0.0 (3/3, 1.000) | **+3.3** (21/16, 0.511) |
| `baseline_lr1e5` | `baseline` (lr 1e-4) | +30.0 (19/4, **0.003**) | +10.0 (10/5, 0.302) | 0.0 (2/2, 1.000) | **+13.3** (31/11, **0.003**) |

**Offline errors** (val set, 520 keyframe predictions per model, from `eval_logs/offline/{baseline_lr1e5,both_lr1e5}.json` via `tables.md`; the lr 2e-5 pair and the released model are shown for reference):

| variant | pos err cm (all kf) | rot err ° (all kf) | pos err cm (interaction kf) | rot err ° (interaction kf) | insert-peg pos err cm (interaction kf) | insert-peg rot err ° (interaction kf) | pos < 1 cm | gripper acc |
|---|---|---|---|---|---|---|---|---|
| `released` | 0.44 | 16.1 | 0.58 | 2.4 | 0.71 | 2.3 | 96% | 99% |
| `baseline_lr2e5` | 0.38 | 15.3 | 0.49 | 3.1 | 0.74 | 4.0 | 96% | 99% |
| `both_lr2e5` | 0.33 | 15.9 | 0.33 | 4.0 | 0.27 | 5.5 | 96% | 99% |
| `baseline_lr1e5` | 0.32 | 14.8 | 0.40 | 2.7 | 0.54 | 2.7 | 97% | 99% |
| `both_lr1e5` | **0.29** | 15.2 | 0.33 | 4.0 | 0.27 | 5.5 | 96% | 99% |

Paired bootstrap differences in position error (cm, 95% CI over val episodes; `tables_extra.md`; `*` = CI excludes 0):

| variant − reference | all keyframes | interaction keyframes |
|---|---|---|
| `both_lr1e5` − `baseline_lr1e5` | −0.04 [−0.13, +0.04] | −0.07 [−0.22, +0.06] |
| `baseline_lr1e5` − `released` | −0.11 [−0.26, +0.01] | −0.18 [−0.42, +0.02] |
| `both_lr1e5` − `released` | **−0.15 [−0.34, −0.01]** * | **−0.25 [−0.56, −0.01]** * |

Training-time validation at the final iteration: `baseline_lr1e5` 5.0 mm final-keypose error (94.9% < 1 cm), and `both_lr1e5` 2.7 mm (97.8%). Token retention for `both_lr1e5` matches `both` and `both_lr2e5`: offline, 90% of in-region coarse tokens kept plus 251 in-region fine tokens. In the rollouts it keeps 88%, with 250 fine tokens and 80% of crops finding the part.

What the lr 1e-5 pair shows:
- **The gentler baseline is the most accurate FPS model offline** (0.32 / 0.40 cm), and it has the lowest interaction-keyframe rotation error of any fine-tuned model (2.7°). In closed loop it also has the highest insert-peg success of the six models evaluated on 100 scenes (59%; +8 vs released, p = 0.24).
- **`both_lr1e5` has the lowest all-keyframe position error of any model (0.29 cm)**, and its error is significantly lower than the released checkpoint's, but only just. Its advantage over its own baseline is small and not significant (−0.04 / −0.07 cm). On insert-peg interaction keyframes it still halves the position error (0.27 vs 0.54 cm).
- **Offline position accuracy and closed-loop success point in opposite directions on insert peg.** The zoom model is twice as accurate in position there, yet 17 points worse in closed loop on 100 scenes. Its insert-peg interaction rotation error is twice the baseline's (5.5° vs 2.7°), and the same pattern holds at lr 2e-5 (5.5° vs 4.0°) and lr 1e-4 (3.4° vs 2.3°, `tables.md`). Together with the yaw failures seen in §8, this suggests insertion fails on rotation, not position, and that the zoom tokens trade some rotation accuracy for position accuracy. **This is a hypothesis; round 3 did not test it.** *Round 4 tested it offline (R4.1): symmetry-aware, the insert-peg gap is 2.9° vs 2.2°, so the offline evidence for it is weak.*

### R3.4 What round 3 changes in the round 1–2 conclusions

- "The released checkpoint is the best configuration" still holds in the sense that nothing beats it. On 100 scenes, though, it is statistically tied with every gently fine-tuned model and with zero-shot part sampling, and `baseline_lr1e5` is nominally 1.7 points ahead.
- "`both_lr2e5` is the best fine-tuned model" no longer holds. On 100 scenes it is the lowest of the six (61%), and `baseline_lr1e5` is the highest (65%). None of these differences is significant.
- "+2 for the methods over the matched baseline at lr 2e-5" becomes −1.7 on 100 scenes. At lr 1e-5 it is −3.0. The methods have no detectable benefit once the baseline is trained gently, and on insert peg they appear to hurt.
- "lr 2e-5 largely fixes the regression (−4 remaining)": on 100 scenes the remaining gap is 0.0 for `baseline_lr2e5` and +1.7 for `baseline_lr1e5`. For FPS baselines, the regression is fully gone. The insert-peg deficit remains only for the part sampling + zoom models (−11 and −9 vs released).
- The lr 1e-4 results, the zoom-control comparisons, the sweeps and the benchmark were not re-run in round 3. They still rest on 50 scenes per task.

## 1. Protocol

**Test scenes.** The main tables use 50 fixed scenes per task (`data/seeds/test`, episodes 0–49), 150 in total. Every variant runs on exactly the same scenes, restored with `reset_to_demo`. In round 3, six variants were evaluated on episodes 0–99 of the same seed set (100 scenes per task), and in round 4 two more (`c2f_lr1e5`, `c2f_lr1e5_1pass`). Those results are in the round-3 and round-4 sections, and their first half is identical to the main tables.

**Closed loop.** At each step the model predicts the next keypose with 100 denoising steps. The controller is RLBench `EndEffectorPoseViaPlanning` without collision checking and with up to 2 planning tries per step. This mirrors upstream `online_evaluation_rlbench/evaluate_policy.py`. An episode ends when the task's success condition fires or after **12 steps**.
- Upstream uses 25 steps. In a 25-step run of the released checkpoint on insert peg, every success happened by step 6, so 12 steps changes no outcome and halves the evaluation cost.
- Fixed per-episode seeds control the policy noise and the instruction paraphrase.

**Fine-tuning.** Every fine-tuned variant is initialised from the released PerAct checkpoint and trained on identical data: 100 demos per task across 3 tasks, one multi-task model.
- 4000 iterations, batch 4 episodes (up to 5 keyframes each), Adam, the same seed and the same augmentation. The learning rate is 1e-4, or 2e-5 for the `_lr2e5` runs and 1e-5 for the `_lr1e5` runs (round 3).
- The checkpoint after the final iteration (`last.pth`) is evaluated. No checkpoint selection is done on test data.
- There is **one training seed per variant**.

**Variants.**

| name | weights | tokens in the 819 budget |
|---|---|---|
| `released` | released 18-task PerAct checkpoint | FPS (upstream) |
| `released_part`, `released_zoom` | released, no training | part-aware sampling / part zoom, applied zero-shot |
| `baseline` | fine-tuned, lr 1e-4 | FPS: the matched baseline |
| `part`, `zoom`, `both` | fine-tuned, lr 1e-4 | part-aware sampling / part zoom / both |
| `baseline_lr2e5`, `both_lr2e5` | fine-tuned, lr 2e-5 | FPS / both |
| `baseline_lr1e5`, `both_lr1e5` | fine-tuned, lr 1e-5 (round 3) | FPS / both |
| `zoom_object`, `zoom_random` | fine-tuned, lr 1e-4 | zoom around the whole object / a random region of the same size (secondary controls) |
| `c2f_lr1e5`, `c2f_lr1e5_1pass` | fine-tuned, lr 1e-5, new parameters at lr 1e-4 (round 4) | 819 FPS coarse tokens (upstream), plus 2048 fine tokens from crops at the gripper and at the predicted keypose, read through a separate gated cross-attention. **No oracle regions.** 2 passes / 1 pass at inference, same checkpoint (R4.2) |

**Statistics.**
- Success-rate intervals are Wilson 95% intervals.
- Variant-to-variant comparisons are **paired** (same scenes) and use the exact two-sided McNemar test on discordant episodes. *wins* = scenes only the variant solved; *losses* = scenes only the reference solved.
- With n = 50 per task, a difference has to be about 15–20 points to reach p < 0.05 on one task. The pooled 150-episode test is the more sensitive one. In the round-3 100-scene comparisons, the pooled test uses 300 paired episodes.
- No correction for multiple comparisons is applied unless stated. Rounds 1–2 report about 75 paired tests (per task and pooled). Round 3 adds 36 on 100 scenes plus 20 for the lr 1e-5 pair on 50 scenes, and round 4 adds 20 on 100 scenes, about 150 in total. Even if no true differences existed, about 7 nominal p < 0.05 results would be expected by chance. Read isolated per-task "significant" results with that in mind. The round-3 and round-4 sections apply Holm (and, in round 3, Bonferroni) corrections to their one nominally significant result each.

## 2. Main result: success rate (50 scenes per task)

Values are success % (successes/episodes) [Wilson 95% CI], on test episodes 0–49. The 100-scene results for six of these variants are in the round-3 section.

| variant | insert peg | sort shape | slide block | pooled (150) | mean of tasks |
|---|---|---|---|---|---|
| **`released`** (no fine-tuning) | **56** (28/50) [42–69] | 44 (22/50) [31–58] | 96 (48/50) [87–99] | **65** (98/150) [57–72] | **65.3** |
| `released_part` (zero-shot) | 48 (24/50) [35–61] | 38 (19/50) [26–52] | **100** (50/50) [93–100] | 62 (93/150) [54–69] | 62.0 |
| `released_zoom` (zero-shot) | 46 (23/50) [33–60] | 38 (19/50) [26–52] | 94 (47/50) [84–98] | 59 (89/150) [51–67] | 59.3 |
| `baseline` (FPS, lr 1e-4) | 26 (13/50) [16–40] | 34 (17/50) [22–48] | 94 (47/50) [84–98] | 51 (77/150) [43–59] | 51.3 |
| `part` | 38 (19/50) [26–52] | 42 (21/50) [29–56] | 90 (45/50) [79–96] | 57 (85/150) [49–64] | 56.7 |
| `zoom` | 34 (17/50) [22–48] | 34 (17/50) [22–48] | 96 (48/50) [87–99] | 55 (82/150) [47–62] | 54.7 |
| `both` | 36 (18/50) [24–50] | 38 (19/50) [26–52] | 96 (48/50) [87–99] | 57 (85/150) [49–64] | 56.7 |
| `baseline_lr2e5` | 48 (24/50) [35–61] | 42 (21/50) [29–56] | 94 (47/50) [84–98] | 61 (92/150) [53–69] | 61.3 |
| `both_lr2e5` | 42 (21/50) [29–56] | **50** (25/50) [37–63] | 98 (49/50) [90–100] | 63 (95/150) [55–71] | 63.3 |
| `baseline_lr1e5` (round 3) | **56** (28/50) [42–69] | 44 (22/50) [31–58] | 94 (47/50) [84–98] | 65 (97/150) [57–72] | 64.7 |
| `both_lr1e5` (round 3) | 40 (20/50) [28–54] | 46 (23/50) [33–60] | 98 (49/50) [90–100] | 61 (92/150) [53–69] | 61.3 |
| `c2f_lr1e5` (round 4, no oracle) | 48 (24/50) [35–61] | 40 (20/50) [28–54] | 92 (46/50) [81–97] | 60 (90/150) [52–67] | 60.0 |
| `c2f_lr1e5_1pass` (round 4, no oracle) | 54 (27/50) [40–67] | 48 (24/50) [35–61] | 92 (46/50) [81–97] | 65 (97/150) [57–72] | 64.7 |
| `zoom_object` | 44 (22/50) [31–58] | 38 (19/50) [26–52] | 92 (46/50) [81–97] | 58 (87/150) [50–66] | 58.0 |
| `zoom_random` | 24 (12/50) [14–37] | 26 (13/50) [16–40] | 96 (48/50) [87–99] | 49 (73/150) [41–57] | 48.7 |

The published 3DDA PerAct success rates are 65.6% on insert peg and 44.0% on sort shape, and slide block is near ceiling. Our reproduction of the released checkpoint lands within those confidence intervals.

### 2a. Paired comparison against the matched fine-tuned baseline

The matched baseline is the comparison the proposal specifies: same data, same fine-tuning recipe, same token budget. For the lr 2e-5 runs the matched reference is `baseline_lr2e5`, and for the lr 1e-5 runs it is `baseline_lr1e5`.

| variant | reference | insert peg Δ (w/l, p) | sort shape Δ (w/l, p) | slide block Δ (w/l, p) | **pooled Δ (w/l, p)** |
|---|---|---|---|---|---|
| `part` | `baseline` | +12.0 (11/5, 0.210) | +8.0 (7/3, 0.344) | −4.0 (2/4, 0.688) | **+5.3** (20/12, 0.215) |
| `zoom` | `baseline` | +8.0 (10/6, 0.454) | 0.0 (7/7, 1.000) | +2.0 (3/2, 1.000) | **+3.3** (20/15, 0.500) |
| `both` | `baseline` | +10.0 (12/7, 0.359) | +4.0 (8/6, 0.791) | +2.0 (3/2, 1.000) | **+5.3** (23/15, 0.256) |
| `both_lr2e5` | `baseline_lr2e5` | −6.0 (7/10, 0.629) | +8.0 (10/6, 0.454) | +4.0 (3/1, 0.625) | **+2.0** (20/17, 0.743) |
| `both_lr1e5` | `baseline_lr1e5` | −16.0 (6/14, 0.115) | +2.0 (4/3, 1.000) | +4.0 (3/1, 0.625) | **−3.3** (13/18, 0.473) |

Δ is in success-rate points, w/l are wins/losses, and p is the exact McNemar p-value. **On these 50 scenes, no comparison against a matched baseline is significant**, on any task or pooled. On 100 scenes (round 3), the two low-lr pairs are −1.7 (p = 0.64) and −3.0 (p = 0.33) pooled, and the lr 1e-5 pair is −17 on insert peg (nominal p = 0.009, not significant after correction).

### 2b. Paired comparison against the released checkpoint

| variant | insert peg Δ (w/l, p) | sort shape Δ (w/l, p) | slide block Δ (w/l, p) | **pooled Δ (w/l, p)** |
|---|---|---|---|---|
| `baseline` | −30.0 (1/16, **0.000**) | −10.0 (5/10, 0.302) | −2.0 (1/2, 1.000) | **−14.0** (7/28, **0.001**) |
| `part` | −18.0 (7/16, 0.093) | −2.0 (8/9, 1.000) | −6.0 (0/3, 0.250) | **−8.7** (15/28, 0.066) |
| `zoom` | −22.0 (7/18, **0.043**) | −10.0 (8/13, 0.383) | 0.0 (2/2, 1.000) | **−10.7** (17/33, **0.033**) |
| `both` | −20.0 (9/19, 0.087) | −6.0 (7/10, 0.629) | 0.0 (2/2, 1.000) | **−8.7** (18/31, 0.085) |
| `baseline_lr2e5` | −8.0 (5/9, 0.424) | −2.0 (6/7, 1.000) | −2.0 (1/2, 1.000) | **−4.0** (12/18, 0.362) |
| `both_lr2e5` | −14.0 (7/14, 0.189) | +6.0 (10/7, 0.629) | +2.0 (2/1, 1.000) | **−2.0** (19/22, 0.755) |
| `baseline_lr1e5` | 0.0 (9/9, 1.000) | 0.0 (4/4, 1.000) | −2.0 (1/2, 1.000) | **−0.7** (14/15, 1.000) |
| `both_lr1e5` | −16.0 (5/13, 0.096) | +2.0 (5/4, 1.000) | +2.0 (2/1, 1.000) | **−4.0** (12/18, 0.362) |
| `zoom_object` | −12.0 (10/16, 0.327) | −6.0 (4/7, 0.549) | −4.0 (2/4, 0.688) | **−7.3** (16/27, 0.126) |
| `zoom_random` | −32.0 (4/20, **0.002**) | −18.0 (2/11, **0.022**) | 0.0 (2/2, 1.000) | **−16.7** (8/33, **0.000**) |

The paired comparisons of the zero-shot variants against the released checkpoint are in §3. On 100 scenes (round 3), `baseline_lr2e5`, `both_lr2e5`, `baseline_lr1e5` and `both_lr1e5` are 0.0, −1.7, +1.7 and −1.3 points vs released pooled, none significant.

### 2c. Effect of the learning rate (same method, lower lr vs higher lr)

| variant | reference | insert peg Δ (w/l, p) | sort shape Δ (w/l, p) | slide block Δ (w/l, p) | pooled Δ (w/l, p) |
|---|---|---|---|---|---|
| `baseline_lr2e5` | `baseline` | +22.0 (13/2, **0.007**) | +8.0 (7/3, 0.344) | 0.0 (2/2, 1.000) | **+10.0** (22/7, **0.008**) |
| `both_lr2e5` | `both` | +6.0 (14/11, 0.690) | +12.0 (10/4, 0.180) | +2.0 (2/1, 1.000) | **+6.7** (26/16, 0.164) |
| `baseline_lr1e5` | `baseline_lr2e5` | +8.0 (11/7, 0.481) | +2.0 (7/6, 1.000) | 0.0 (3/3, 1.000) | **+3.3** (21/16, 0.511) |

On 100 scenes (round 3), lr 1e-5 vs lr 2e-5 is +1.7 (p = 0.60) for the baseline and +0.3 (p = 1.00) for part sampling + zoom.

## 3. Zero-shot: the methods on the released weights (no training)

| variant vs `released` | insert peg Δ (w/l, p) | sort shape Δ (w/l, p) | slide block Δ (w/l, p) | pooled Δ (w/l, p) |
|---|---|---|---|---|
| `released_part` | −8.0 (3/7, 0.344) | −6.0 (3/6, 0.508) | +4.0 (2/0, 0.500) | **−3.3** (8/13, 0.383) |
| `released_zoom` | −10.0 (7/12, 0.359) | −6.0 (2/5, 0.453) | −2.0 (1/2, 1.000) | **−6.0** (10/19, 0.136) |

Neither method helps without training. On 100 scenes (round 3), `released_part` is level with the released checkpoint (+0.3, 20/19, p = 1.00), so its −3.3 here is noise. Part-aware sampling only changes *which* coarse tokens the released model attends to, and costs 3 points (not significant); it is the only variant that solved all 50 slide-block scenes. Zoom hands the released model fine-scale tokens of a kind it never saw in training, and costs 6 points (not significant). Offline, zero-shot part sampling is slightly but consistently *less* accurate than the released model (+0.03 cm position error, bootstrap CI [+0.02, +0.05]; §5).

## 4. Secondary comparisons: does focusing on the *part* matter?

All three zoom variants use the same budget (563 FPS coarse + 256 fine tokens), the same 8 crops of 128 × 128 and the same recipe (lr 1e-4). They differ only in where the crops land.

| comparison | insert peg Δ (w/l, p) | sort shape Δ (w/l, p) | slide block Δ (w/l, p) | pooled Δ (w/l, p) |
|---|---|---|---|---|
| part zoom vs whole-object zoom | −10.0 (8/13, 0.383) | −4.0 (7/9, 0.804) | +4.0 (4/2, 0.688) | **−3.3** (19/24, 0.542) |
| part zoom vs random-region zoom | +10.0 (12/7, 0.359) | +8.0 (9/5, 0.424) | 0.0 (2/2, 1.000) | **+6.0** (23/14, 0.188) |
| whole-object zoom vs random-region zoom | +20.0 (16/6, 0.052) | +12.0 (8/2, 0.109) | −4.0 (1/3, 0.625) | **+9.3** (25/11, **0.029**) |

Offline position error, paired by keyframe, with 95% CIs from resampling val episodes (`tables_extra.md`):

| comparison | Δ pos err, all keyframes (cm) | Δ pos err, interaction keyframes (cm) |
|---|---|---|
| part zoom − whole-object zoom | −0.03 [−0.12, +0.04] | −0.02 [−0.13, +0.06] |
| part zoom − random-region zoom | **−0.18 [−0.33, −0.06]** | **−0.31 [−0.57, −0.10]** |

**Answer: focusing the zoom matters; focusing on the *part* rather than the whole object does not, in these experiments.**
- Random-region zoom is the worst fine-tuned model (49%, below even the FPS baseline's 51%) and the least accurate offline (0.71 cm interaction error). Spending 256 tokens on the wrong place costs accuracy.
- Whole-object zoom (58%) is level with or slightly ahead of part zoom (55%) in closed loop, and the two are equally accurate offline. Whole-object crops have lower magnification (1.7× vs 2.5×) but find the object more often (89% vs 81% of crops; §6).
- The ordering object ≥ part > random fits "zoom helps when it looks at the task-relevant area". It does not support the proposal's specific claim that part-level granularity is what matters.

## 5. Alignment errors on held-out demos (offline)

The offline evaluation uses the 60 validation episodes (20 per task) × 2 seeds, 520 keyframe predictions per variant. Each prediction runs the full 100-step denoising and is compared with the demonstrated next keypose. *Interaction keyframes* are the second half of each episode (`kf ≥ T/2`): place, insert and push.

Pooled over the three tasks:

| variant | pos err cm (all kf) | rot err ° (all kf) | **pos err cm (interaction kf)** | rot err ° (interaction kf) | insert-peg pos err cm (interaction kf) | pos < 1 cm | gripper acc |
|---|---|---|---|---|---|---|---|
| `released` | 0.44 | 16.1 | 0.58 | 2.4 | 0.71 | 96% | 99% |
| `released_part` | 0.47 | 16.1 | 0.62 | 2.6 | 0.76 | 95% | 98% |
| `released_zoom` | 0.46 | 16.6 | 0.58 | 3.7 | 0.55 | 95% | 98% |
| `baseline` | 0.48 | 13.9 | 0.57 | 3.2 | 0.63 | 95% | 99% |
| `part` | 0.50 | 14.9 | 0.52 | 3.3 | 0.60 | 93% | 99% |
| `zoom` | 0.39 | 15.7 | 0.40 | 3.3 | 0.30 | 96% | 98% |
| `both` | 0.35 | 15.1 | 0.35 | 3.6 | 0.23 | 95% | 98% |
| `baseline_lr2e5` | 0.38 | 15.3 | 0.49 | 3.1 | 0.74 | 96% | 99% |
| `both_lr2e5` | 0.33 | 15.9 | **0.33** | 4.0 | 0.27 | 96% | 99% |
| `baseline_lr1e5` | 0.32 | 14.8 | 0.40 | 2.7 | 0.54 | 97% | 99% |
| `both_lr1e5` | 0.29 | 15.2 | **0.33** | 4.0 | 0.27 | 96% | 99% |
| `c2f_lr1e5` (round 4, no oracle) | **0.28** | 15.6 | **0.33** | 2.6 | 0.44 | 97% | 99% |
| `c2f_lr1e5_1pass` (round 4, no oracle) | **0.28** | 15.4 | **0.33** | 2.4 | 0.44 | 97% | 99% |
| `zoom_object` | 0.42 | 14.5 | 0.43 | 3.5 | 0.37 | 95% | 99% |
| `zoom_random` | 0.57 | 14.9 | 0.71 | 3.5 | 0.74 | 93% | 98% |

Per-task rows are in `results/tables.md` (section *offline*).

Paired differences in position error (cm), with 95% CIs from an episode-level bootstrap. `*` marks a CI that excludes 0.

| variant − reference | all keyframes | interaction keyframes |
|---|---|---|
| `part` − `baseline` | +0.02 [−0.12, +0.14] | −0.05 [−0.30, +0.16] |
| `zoom` − `baseline` | −0.09 [−0.31, +0.05] | −0.17 [−0.55, +0.06] |
| `both` − `baseline` | −0.12 [−0.35, +0.00] | **−0.23 [−0.60, −0.01]** * |
| `both_lr2e5` − `baseline_lr2e5` | −0.05 [−0.23, +0.09] | −0.16 [−0.43, +0.05] |
| `both_lr2e5` − `released` | −0.11 [−0.31, +0.06] | **−0.25 [−0.57, −0.00]** * |
| `baseline` − `released` | +0.04 [−0.08, +0.14] | −0.01 [−0.22, +0.15] |
| `both_lr1e5` − `baseline_lr1e5` | −0.04 [−0.13, +0.04] | −0.07 [−0.22, +0.06] |
| `baseline_lr1e5` − `released` | −0.11 [−0.26, +0.01] | −0.18 [−0.42, +0.02] |
| `both_lr1e5` − `released` | **−0.15 [−0.34, −0.01]** * | **−0.25 [−0.56, −0.01]** * |

How to read these:
- **Zoom reduces position error where the proposal predicts it should.** On insert-peg interaction keyframes, error falls from 0.63 cm (baseline) to 0.30 (zoom) and 0.23 (both). It is 0.27 for `both_lr2e5` vs 0.74 for `baseline_lr2e5`, and 0.27 for `both_lr1e5` vs 0.54 for `baseline_lr1e5`. Pooled, only `both` vs `baseline`, `both_lr2e5` vs `released` and `both_lr1e5` vs `released` have CIs that exclude 0, and only just. The gentler lr 1e-5 baseline closes much of the pooled gap by itself: `both_lr1e5` − `baseline_lr1e5` is only −0.04 / −0.07 cm, not significant.
- **Part-aware sampling alone does not improve offline accuracy**, although it is ahead in closed loop at lr 1e-4.
- **Rotation is not improved.** Interaction-keyframe rotation error is 2.4° for the released model and 2.7–4.0° for every fine-tuned model. The lowest is `baseline_lr1e5` (2.7°), and the zoom variants are among the highest. On insert peg the zoom models are consistently worse than their matched FPS baselines at interaction keyframes: 3.4° vs 2.3° (lr 1e-4), 5.5° vs 4.0° (lr 2e-5) and 5.5° vs 2.7° (lr 1e-5) (`tables.md`, offline section). The large all-keyframe rotation errors (14–17°) come almost entirely from the first keyframe, the grasp: in the variants checked (`released`, `baseline`, `both`), its mean error is 74–114° on insert peg and sort shape, while every later keyframe averages ≤ 11°. This most likely reflects the 90° symmetry of the ring and shapes, which the quaternion metric does not account for. It should not be read as a real 15° error. **Round 4 confirmed this** (R4.1): symmetry-aware, the all-keyframe error is 3.3–3.9°, and the insert-peg interaction-keyframe gap between `both_lr1e5` and `baseline_lr1e5` shrinks from 5.5° vs 2.7° to 2.9° vs 2.2°.
- **The offline gains do not carry over to closed loop.** `both` has the lowest offline error at lr 1e-4 but is only +5 points (n.s.) in closed loop. `both_lr2e5` and `both_lr1e5` are the most accurate models offline at interaction keyframes (0.33 cm each), yet both trail the released checkpoint on insert peg: 42% and 40% vs 56% here, and 40% and 42% vs 51% on 100 scenes. On 100 scenes `both_lr1e5` is also 17 points below its own baseline on insert peg, although its insert-peg position error is half the baseline's.

**Training-time validation** (8 val batches at the final iteration, from `logs/train_<name>.log`) is noisy. Over the four checkpoints, the baseline's final-keypose error ranged from 5.5 to 9.3 mm, so it is shown only for completeness.

| variant | final-keypose pos err (mm) | pos < 1 cm | quaternion L1 | quat L1 < 0.025 | gripper acc |
|---|---|---|---|---|---|
| `baseline` | 5.6 | 92.5% | 0.167 | 49.0% | 95.7% |
| `part` | 6.7 | 90.6% | 0.169 | 40.1% | 95.7% |
| `zoom` | 4.4 | 93.6% | 0.163 | 51.3% | 95.7% |
| `both` | 4.4 | 95.0% | 0.135 | 42.3% | 95.0% |
| `baseline_lr2e5` | 5.8 | 94.1% | 0.177 | 68.6% | 95.7% |
| `both_lr2e5` | 2.8 | 96.3% | 0.158 | 61.1% | 95.7% |
| `baseline_lr1e5` | 5.0 | 94.9% | 0.166 | 71.9% | 95.7% |
| `both_lr1e5` | 2.7 | 97.8% | 0.145 | 60.4% | 95.7% |
| `zoom_object` | 5.0 | 92.7% | 0.135 | 54.9% | 95.7% |
| `zoom_random` | 6.4 | 90.6% | 0.130 | 48.0% | 95.7% |

## 6. Token retention: where the 819-token budget goes

"In-region" means the token's 3D position lies inside an oracle box, padded by 1 cm. Region 0 is the manipulated part and region 1 is the receiving part; zoom controls use their own boxes.

**Offline (val keyframes).** The FPS models (released, baseline, baseline_lr2e5) were given part regions only to measure retention. FPS itself ignores them.

| run | in-region coarse available | kept | **retention** | share of 819 budget on parts | in-region fine tokens | crop magnification | crops with the part visible |
|---|---|---|---|---|---|---|---|
| FPS: `released` / `baseline` / `baseline_lr2e5` | 217 | 91 / 91 / 91 | **60%** | 11% | – | – | – |
| FPS: `baseline_lr1e5` | 217 | 89 | 59% | 11% | – | – | – |
| part sampling: `part`, `released_part` | 217 | 198 | **97%** | 24% | – | – | – |
| part zoom: `zoom` | 217 | 78 | 54% | 10% | 251 | 2.53× | 81% |
| part zoom: `released_zoom` | 217 | 69 | 49% | 8% | 251 | 2.53× | 81% |
| both: `both`, `both_lr2e5`, `both_lr1e5` | 217 | 169 | 90% | 21% | 251 | 2.53× | 81% |
| `zoom_object` (object boxes) | 1085 | 278 | 33% | 34% | 256 | 1.69× | 89% |
| `zoom_random` (random boxes) | 30 | 4 | 12% | 1% | 155 | 1.68× | 41% |

**Closed-loop rollouts (all test steps), from `tables.md`:** `part` keeps 95% of in-region coarse tokens, `both` 87% and `both_lr2e5` / `both_lr1e5` 88%, with `zoom` at 55% and `released_part` at 96%. The zoom variants hold about 250 in-region fine tokens at 2.43–2.49× magnification, and 79–80% of crops find the part.

- **FPS already keeps 60% of part tokens**, about 91 tokens. Part-aware sampling raises that to 97%, which more than doubles the share of the budget spent on parts (11% → 24%). This change in what the model attends to is real but, by itself, gives no measurable accuracy gain.
- Zoom adds about 250 in-region fine tokens per step: roughly 2.7× as many in-region tokens as FPS keeps, at 2.5× the resolution. That is the one change that moves the offline error.
- In about 19% of (region, camera) pairs the part is not visible (occluded, or outside that camera's view), and the crop falls back to the full image.

## 7. Eval-time sweeps (offline)

**These are eval-time sweeps: each model was trained once with the default settings** (no noise, margin 0.25, 256 zoom tokens, rel_cap 0.5), and only the inference-time setting was changed. They show sensitivity, not what training with that setting would give. Errors are offline (§5), in cm and degrees, pooled over tasks.

**Localisation noise.** Each region box is shifted by a random 3D offset (per axis, std σ), drawn independently per keyframe and per region.

| model | σ (m) | pos err (all kf) | pos err (interaction kf) | rot err ° (interaction kf) | insert-peg pos err (interaction kf) | crops with the part visible |
|---|---|---|---|---|---|---|
| `zoom` | 0 | 0.39 | 0.40 | 3.3 | 0.30 | 81% |
| `zoom` | 0.01 | 0.40 | 0.42 | 3.3 | 0.31 | 79% |
| `zoom` | 0.02 | 0.44 | 0.48 | 3.6 | 0.42 | 73% |
| `zoom` | 0.04 | 0.53 | 0.63 | 3.8 | 0.62 | 57% |
| `part` | 0 | 0.50 | 0.52 | 3.3 | 0.60 | – |
| `part` | 0.01 | 0.50 | 0.52 | 3.3 | 0.59 | – |
| `part` | 0.02 | 0.50 | 0.52 | 3.4 | 0.60 | – |
| `part` | 0.04 | 0.52 | 0.55 | 3.6 | 0.67 | – |
| `both` | 0 | 0.35 | 0.35 | 3.6 | 0.23 | 81% |
| `both` | 0.01 | 0.37 | 0.37 | 4.0 | 0.24 | 79% |
| `both` | 0.02 | 0.40 | 0.42 | 4.0 | 0.28 | 73% |
| `both` | 0.04 | 0.46 | 0.52 | 4.3 | 0.34 | 57% |

For reference, the `baseline` without regions has interaction error 0.57 cm overall and 0.63 cm on insert peg.
- 1 cm of noise is harmless.
- At 2 cm, about half of zoom's offline gain over the baseline is gone (interaction error 0.48 vs 0.40 clean and 0.57 for the baseline).
- At 4 cm, `zoom` is *worse* than the baseline (0.63 vs 0.57), because only 57% of crops still contain the part. `both` degrades more gently (0.52).
- Part sampling is insensitive to noise, consistent with its small effect overall.

**Crop margin** (`zoom`; margin as a fraction of box size added around the part):

| margin | 0.0 | 0.1 | **0.25 (default)** | 0.5 | 1.0 |
|---|---|---|---|---|---|
| pos err (all kf) | 0.42 | 0.39 | 0.39 | 0.41 | 0.44 |
| pos err (interaction kf) | 0.44 | 0.40 | 0.40 | 0.43 | 0.48 |
| insert-peg pos err (interaction kf) | 0.41 | 0.31 | 0.30 | 0.30 | 0.40 |

Margins of 0.1–0.5 are equivalent. A crop that is too tight (0.0) or too loose (1.0) is worse.

**Zoom token budget** (`zoom`; fine tokens out of 819, with the rest FPS coarse tokens):

| fine tokens | 128 | **256 (default)** | 384 |
|---|---|---|---|
| pos err (all kf) | 0.38 | 0.39 | 0.40 |
| pos err (interaction kf) | 0.40 | 0.40 | 0.41 |
| rot err ° (interaction kf) | 3.5 | 3.3 | 3.6 |

Flat. 128 fine tokens already capture the benefit, which fits the observation that only about 250 of the fine tokens fall in-region anyway.

**rel_cap** (`part`; maximum share of the budget for in-region coarse tokens):

| rel_cap | 0.25 | **0.5 (default)** | 0.75 |
|---|---|---|---|
| retention of in-region coarse tokens | 84% | 97% | 99% |
| pos err (all kf) | 0.50 | 0.50 | 0.50 |
| pos err (interaction kf) | 0.51 | 0.52 | 0.52 |

No effect on accuracy.

## 8. Failure types

| variant | insert peg: success / timeout / planner error | sort shape | slide block | mean steps to success (peg / shape / block) |
|---|---|---|---|---|
| `released` | 28 / 22 / 0 | 22 / 28 / 0 | 48 / 2 / 0 | 5.04 / 5.09 / 3.19 |
| `released_part` | 24 / 26 / 0 | 19 / 31 / 0 | 50 / 0 / 0 | 5.04 / 5.11 / 3.26 |
| `released_zoom` | 23 / 27 / 0 | 19 / 31 / 0 | 47 / 3 / 0 | 5.04 / 5.16 / 3.15 |
| `baseline` | 13 / 34 / 3 | 17 / 33 / 0 | 47 / 3 / 0 | 5.08 / 5.00 / 3.15 |
| `part` | 19 / 28 / 3 | 21 / 29 / 0 | 45 / 5 / 0 | 5.21 / 5.29 / 3.07 |
| `zoom` | 17 / 33 / 0 | 17 / 33 / 0 | 48 / 2 / 0 | 5.00 / 4.88 / 3.19 |
| `both` | 18 / 32 / 0 | 19 / 31 / 0 | 48 / 2 / 0 | 5.00 / 5.68 / 3.19 |
| `baseline_lr2e5` | 24 / 26 / 0 | 21 / 29 / 0 | 47 / 3 / 0 | 5.00 / 4.95 / 3.15 |
| `both_lr2e5` | 21 / 27 / 2 | 25 / 25 / 0 | 49 / 1 / 0 | 5.00 / 5.04 / 3.22 |
| `baseline_lr1e5` | 28 / 22 / 0 | 22 / 27 / 1 | 47 / 3 / 0 | 5.00 / 5.27 / 3.17 |
| `both_lr1e5` | 20 / 30 / 0 | 23 / 27 / 0 | 49 / 1 / 0 | 5.00 / 5.04 / 3.22 |
| `c2f_lr1e5` (round 4) | 24 / 26 / 0 | 20 / 30 / 0 | 46 / 4 / 0 | 5.00 / 5.10 / 3.11 |
| `c2f_lr1e5_1pass` (round 4) | 27 / 22 / 1 | 24 / 26 / 0 | 46 / 4 / 0 | 5.00 / 5.04 / 3.11 |
| `zoom_object` | 22 / 28 / 0 | 19 / 31 / 0 | 46 / 4 / 0 | 5.00 / 5.26 / 3.11 |
| `zoom_random` | 12 / 37 / 1 | 13 / 37 / 0 | 48 / 2 / 0 | 5.00 / 4.92 / 3.19 |

Almost every failure is a timeout: the arm reaches every predicted pose, but the poses are not accurate enough for the insertion or placement to register. On episodes 0–49 there are 11 planner errors out of 2250 episodes (15 variants × 150): 10 on insert peg and 1 on sort shape (`baseline_lr1e5`). On episodes 50–99 the round-3 variants add one more, for `both_lr2e5` on insert peg (3 in total over 100 scenes), and the round-4 variants add none. Successful episodes take the same number of steps in every variant, so the methods change *whether* the task succeeds, not how quickly.

In the released checkpoint's insert-peg smoke-test failures we inspected by hand, the grasp position was right to within about 2 mm but the gripper yaw was about 50° off relative to the ring. That yaw error is the fine-geometry error the methods target. Consistent with §5, zoom improves position but not rotation, which may explain why the offline gains do not show up as successes. Round 4 (R4.1) found that, once symmetry is accounted for, offline rotation errors are small for every model (about 2° at interaction keyframes), so this explanation holds at most for closed-loop states, which the offline metric does not cover. The **Failure analysis** section measures this in closed loop. Insert-peg failures hold the ring rotated in the gripper (median 13° vs 4° in successes); the ring then jams on the spoke, and the policy does not compensate.

## 9. Inference cost (clean benchmark)

The benchmark ran on an idle T4 at batch 1 with the released weights, on one insert-peg val frame. Each closed-loop step includes the full 100-step denoising. Results are the mean and minimum over 20 repetitions after 2 warm-up runs (`results/offline/bench_infer.json`).

| configuration | s/step (mean) | s/step (min) | vs FPS | peak GPU memory allocated |
|---|---|---|---|---|
| FPS (upstream) | 1.86 | 1.84 | – | 352 MiB |
| part-aware sampling | 2.03 | 2.01 | +9% | 352 MiB |
| part zoom | 1.88 | 1.87 | +1% | 352 MiB |
| both | 2.01 | 1.99 | +8% | 352 MiB |

- Part sampling adds two subset-FPS passes. Zoom adds one backbone pass over 8 crops of 128 × 128, about 50% of the full-image pixels, once per step rather than once per denoising step. That is why zoom is nearly free.
- Peak allocated memory is the same in every configuration, to within 1 MiB. At batch 1 it is set by the weights and the full-image encoding, and the crop pass is smaller than that.
- The per-step times recorded during the rollouts (5–6.5 s) are inflated because a training job shared the GPU. Use the clean numbers above.
- The round-4 `c2f` models were not benchmarked here. Two passes run the full denoising twice per step: in the rollouts, under identical GPU sharing, 2 passes took 1.9× as long as 1 pass (R4.5).

## 10. Discussion

**What beats what.**
- *Against the matched fine-tuned baseline (lr 1e-4)*, all three methods are ahead pooled (part +5.3, zoom +3.3, both +5.3 points), mostly on insert peg (+8 to +12). This is the direction the proposal predicted, but **none of these differences is statistically significant**: the smallest pooled p is 0.215.
- *At lr 2e-5 and lr 1e-5*, the matched gap disappears or reverses. On 50 scenes it is +2.0 (p = 0.74) and −3.3 (p = 0.47); on 100 scenes it is −1.7 (p = 0.64) and −3.0 (p = 0.33). Insert peg goes the wrong way in every low-lr comparison (−13 and −17 on 100 scenes). Once the baseline is trained well, part sampling + zoom gives no closed-loop benefit at all, even with 300 paired episodes per comparison.
- *Against the released checkpoint*, nothing is better. On 100 scenes every configuration tested is within 2 points of it (pooled p ≥ 0.60). The nominal leader is `baseline_lr1e5` (+1.7). Of the two method models, `both_lr2e5` (−1.7) and `both_lr1e5` (−1.3) are ahead on sort shape (+6, +5) and behind on insert peg (−11, −9).
- *Zero-shot* application to the released weights does not help (−3.3 and −6.0 on 50 scenes, n.s.; part sampling +0.3 on 100 scenes).

**Best configuration overall:** no configuration beats the **released checkpoint** (65%, 98/150 on 50 scenes; 63%, 189/300 on 100 scenes). On 100 scenes it is statistically tied with `baseline_lr1e5` (65%), `c2f_lr1e5` (65%, round 4, no oracle), `baseline_lr2e5` (63%), `released_part` (63%), `c2f_lr1e5_1pass` (63%), `both_lr1e5` (62%) and `both_lr2e5` (61%). Round 2 named `both_lr2e5` the best fine-tuned model (63% on 50 scenes). On 100 scenes it ranks last of these six, and the nominally best fine-tuned model is the plain FPS baseline at lr 1e-5. None of these orderings is significant. The method models are the most accurate offline at interaction keyframes (0.33 cm vs 0.58 cm for the released model), but that **does not translate into closed-loop success**.

**The fine-tuning regression.** Fine-tuning the 18-task released model on 300 demos of 3 tasks at lr 1e-4 and batch 4 costs 14 points (p = 0.001), almost all on insert peg (56% → 26%). Lowering the learning rate removes it for the FPS baseline. `baseline_lr2e5` is +10 over `baseline` (p = 0.008, 50 scenes), and on 100 scenes it ties the released checkpoint (0.0), including on insert peg (+2). `baseline_lr1e5` is +1.7 pooled and +8 on insert peg (n.s.). Round 2's estimate of a −4 residual regression on 50 scenes came mostly from episodes 0–49 favouring the released checkpoint (R3.1). The methods' lr 1e-4 "gain" was therefore most likely recovered regression rather than a real improvement: with a poorly tuned recipe, the methods may have acted partly as a regulariser. With a gentle recipe they do not help, and on insert peg they appear to hurt.

**Does the part matter?** Zoom that looks at the task-relevant area beats zoom at random locations, both offline (significant) and in closed loop (object vs random significant; part vs random not). Part-level crops do no better than whole-object crops, in closed loop or offline. The data therefore support "spend fine tokens on the relevant object". They do not support "spend them on the relevant *part*".

**Offline vs closed loop.** Zoom consistently and substantially lowers position error at interaction keyframes, roughly halving it on insert peg. That gain does not show up as more successes; at low learning rates, insert peg success actually goes *down*. Two likely reasons, neither tested directly:
- Rotation error, the dominant failure mode on insert peg, does not improve. It is higher for the zoom models than for their matched FPS baselines (insert-peg interaction keyframes: 5.5° vs 2.7° at lr 1e-5). *Round 4 update:* most of that gap is symmetry-equivalent orientations; scored with symmetry it is 2.9° vs 2.2° (R4.1). Offline, this reason is now weak.
- The remaining position errors (about 0.3–0.6 cm) may already be below what matters for these tasks.

Round 3 rules out a third explanation offered in round 2, that the sample size was too small. With 100 scenes per task the pooled matched-pair estimates are −1.7 and −3.0, not a hidden positive effect.

**Without oracle regions (round 4).** Coarse-to-fine zoom centred on the gripper and on the model's own prediction ties its matched baseline exactly (194 vs 194 of 300). Its gate stayed nearly closed, so this tests a design that did not learn to use its zoom, rather than non-oracle zoom in general (R4.6).

**Limitations.**
- **Oracle regions.** All part, zoom and both results use ground-truth boxes from the simulator, which is privileged information a real robot does not have. The noise sweep shows that zoom's offline gain survives about 1 cm of localisation error, halves at 2 cm and reverses at 4 cm. A real part detector would need to localise parts to within about 1–2 cm.
- **n = 50 scenes per task for most variants.** Per-task differences under about 15–20 points cannot be resolved at n = 50. Eight variants have 100 scenes per task (rounds 3 and 4), which narrows the pooled CIs to about ±5–6 points. With about 150 uncorrected tests in total, a few nominal p < 0.05 results are expected by chance. The lr 1e-4 variants, zoom controls and zero-shot zoom were not extended to 100 scenes.
- **One training seed per variant.** Seed-to-seed variance in fine-tuning is not measured, and could well be as large as the method effects reported here: the lr 1e-4 vs lr 2e-5 baselines alone differ by 10 points. The insert-peg drop for part sampling + zoom appears with two separately trained models (lr 2e-5 and lr 1e-5), which makes a single unlucky seed a less likely explanation, but it is not ruled out.
- **Short fine-tuning.** 4000 iterations at batch 4 is about 16k episode samples, far less than the released model's training. Three learning rates were tried (1e-4, 2e-5, 1e-5), and `last.pth` is always used.
- **Three tasks only.** Slide block is at ceiling for every variant and contributes little signal.
- **Offline metrics.** The validation set is small (60 episodes). The rotation metric in §5 and `tables.md` is not symmetry-aware; the symmetry-aware version (R4.1) exists for five models only. All offline metrics are teacher-forced on demo states and do not measure closed-loop errors.
- **c2f was tried in one configuration.** One crop size (6 cm half-width), one gate design, one recipe and one seed. The gate barely opened (R4.4), and no gate-ablation or longer-training run was done, so the result is about this design and recipe, not about non-oracle zoom in general.

## 11. Where the numbers come from

- `results/tables.md`: success, paired tests against `baseline` and `released`, failure types, rollout token statistics, training validation and offline errors. Built by `python partzoom/make_package.py`.
- `results/tables_extra.md`: the lr 2e-5, lr 1e-5 and zoom-control paired tests, offline token retention, offline bootstrap CIs, sweeps and the benchmark. Built by `python partzoom/extra_tables.py`, run after `make_package.py`.
- `results/tables_100scenes.md`: rounds 3–4, success on 100 scenes per task (episodes 0–99) and the paired McNemar tests on them. Built by `python partzoom/ext_tables.py`.
- `results/rotation_symmetry.md`: round 4, raw vs symmetry-aware rotation errors, built by `python partzoom/sym_rot.py results/offline_sym/{released,baseline_lr1e5,both_lr1e5,c2f_lr1e5_1pass,c2f_lr1e5}.json`. `results/offline_sym/` holds the offline re-runs with raw predicted and demonstrated poses.
- `results/compensation.md`: oracle in-hand compensation and grasp-yaw tables (In-hand compensation section), built by `python partzoom/comp_summary.py <task>`, `python partzoom/trace_summary.py <task>` and `python partzoom/offline_kf_yaw.py`, from `results/comp/` (per-episode `none`/`release`/`carry` runs, grasp traces, expert in-hand references) and `results/offline_sym/`. Commands: `code/partzoom/tmux/comp.sh`.
- `results/copy_test.md`: the Copying test, built by `python partzoom/copy_summary.py` from `results/copy/` (offline history-perturbation rows; closed-loop `pre_<delta>_<task>.jsonl`, where `align` is PRIVILEGED). Commands: `code/partzoom/tmux/copy_a.sh`, `copy_b.sh`.
- `results/dart_ablations.md`: the DART ablations (D.4): loss checks, quick probes with the |δ| ≥ 15° columns, `dart8_p1` closed loop and copying test, and the pre-grasp seed spread. Built from `results/dart_probe/quick/`, `results/losscheck/`, `results/rollouts/dart8_p1/`, `results/copy/dart8_p1/` and `results/offline_sym/` by `python partzoom/probe_quick.py`, `python partzoom/dart_summary.py dart8_p1` and `python partzoom/kf0_seed_spread.py`. Commands: `code/partzoom/tmux/abl.sh`, `fit.sh`, `fit_long.sh`, `fit_long2.sh`, `finish_abl.sh`.
- `results/dart.md`: the DART fine-tune (success, closed-loop grasp yaw, copying-test slopes, probe), built by `python partzoom/dart_summary.py` from `results/rollouts/dart_lr1e5/`, `results/copy/dart_lr1e5/` and `results/dart_probe/`. Offline kf0/kf1 yaw: `python partzoom/offline_kf_yaw.py` on `results/offline_sym/dart_lr1e5.json`. Commands: `code/partzoom/tmux/dart.sh`, `dart2.sh`, `dart_more.sh`, `abl.sh`.
- `figs/success_rates.png`: 50-scene success rates, built by `python partzoom/make_fig.py`.
- Raw data: `results/rollouts/<variant>/<task>.jsonl` (one line per episode) and `results/offline/<name>.json` (one row per val keyframe and seed). The main tables read only episodes 0–49 (`analyze.load_rollouts` defaults to `episodes=(0, 50)`), even for variants whose files contain episodes 0–99. The exact commands are in `code/partzoom/pipeline*.sh`, `code/partzoom/tmux/eval_worker.sh` and, for rounds 3 and 4, `code/partzoom/tmux/r3_*.sh` and `r4_*.sh` (`r4_sym.sh`, `r4_train.sh`, `r4_eval.sh`, `r4_final.sh`). `logs/pipeline.log` is the timeline.
