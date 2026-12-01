# Results: part-aware sampling and part zoom for 3D Diffuser Actor

> **Status: final after round 3 (2026-11-24).** Rounds 1–2: 11 variants × 3 tasks × 50 closed-loop episodes (test episodes 0–49), plus all offline evaluations, eval-time sweeps and the clean inference benchmark. Round 3: four of those variants were evaluated on 100 scenes per task (episodes 0–99), and a new matched pair at lr 1e-5 (`baseline_lr1e5`, `both_lr1e5`) was trained and evaluated on 100 scenes and offline. Every run completed, so nothing had to be rerun.
>
> **Regions are oracle, privileged simulator information** (DATASET.md §5). Every number with "part", "zoom" or "both" in its name uses ground-truth part boxes.
>
> > **Round 4 (2026-11-25): grasp yaw.** Four models (`released`, `baseline_lr1e5`, `both_lr1e5`, and `zoom_object`, which was trained at lr 1e-4 and is therefore confounded with the training recipe) were re-run on 100 insert-peg and 100 sort-shape scenes with a new grasp-yaw metric. Its numbers come from `results/grasp_yaw.md`; see the round-4 section.
>
> > **Round 5 (2026-11-26): grasp-phase zoom and zoom-to-cross-attention.** Three new lr 1e-5 models (`grasp_zoom_xattn`, `zoom_xattn`, and a second baseline seed `baseline_lr1e5_s1`), offline val with predicted-grasp yaw and 100 insert + 100 sort closed-loop scenes. Its numbers come from `results/r5_disruption.md`, `results/r5_val_grasp_yaw.md` and `results/r5_closed_loop.md`; see the round-5 section.
>
> > **Round 6a (2026-11-26): yaw diagnostics, no training.** Oracle grasp yaw in closed loop (`baseline_lr1e5`, 100 insert + 100 sort, three conditions), approach-vs-grasp yaw from the round 4–5 logs and offline val, and a linear probe of object yaw from frozen CLIP and SAM2 features. Its numbers come from `results/diag_oracle_yaw.md`, `results/diag_approach_yaw.md` and `results/diag_probe_yaw.md`; see the round-6a section and the bullets marked **[r6a]**.
>
> > **Round 6b (2026-11-27): de-copying and the probe-guided approach.** Two de-copy models (`decopy_lr1e5`, `_s1`: `baseline_lr1e5`'s recipe plus re-rendered wrong-yaw hovers), their copy slope, offline val and 100 insert + 100 sort closed loop; and the probe-guided approach (approach yaw from a linear probe on the policy's own kf-0 tokens) with robustness runs. Its numbers come from the `results/r6_*.md` files; see the round-6b section and the bullets marked **[r6b]**.
>
> Every number below comes from `results/tables.md` (`code/partzoom/make_package.py`), `results/tables_extra.md` (`code/partzoom/extra_tables.py`) or `results/tables_100scenes.md` (`code/partzoom/ext_tables.py`), except the round-4 section and the bullets marked **[yaw]**, which come from `results/grasp_yaw.md` (`code/partzoom/grasp_yaw_summary.py`), and the round-5 section and bullets marked **[r5]**, which come from the three `results/r5_*.md` files (`val_grasp_yaw.py`, `r5_summary.py`). All three are computed from the raw per-episode files in `results/rollouts/` and `results/offline/`. The per-half split in the round-3 section is the 100-scene counts minus the 50-scene counts, and the per-half insert-peg deltas were computed from the same rollout files.

## Key findings

Results on 100 scenes per task (round 3) are marked **[100]**. All others use the 50 scenes per task of the main tables (episodes 0–49), which are also the first half of the 100-scene set.

- **No configuration beats the released 3DDA checkpoint.** [100] All six configurations evaluated on 300 episodes are within 2 points of the released checkpoint's **63% (189/300)**, and none differs significantly from it (paired McNemar):
  - `baseline_lr1e5`: 65% (194/300), +1.7, p = 0.60
  - `released_part`: 63% (190/300), +0.3, p = 1.00
  - `baseline_lr2e5`: 63% (189/300), 0.0, p = 1.00
  - `both_lr1e5`: 62% (185/300), −1.3, p = 0.72
  - `both_lr2e5`: 61% (184/300), −1.7, p = 0.64

  On the 50-scene set the released checkpoint still has the top pooled result (98/150), one episode ahead of `baseline_lr1e5` (97/150).
- **Part sampling + part zoom does not beat its matched baseline. On 100 scenes it is slightly behind at both low learning rates.** [100] `both_lr2e5` vs `baseline_lr2e5`: −1.7 points pooled (p = 0.64). `both_lr1e5` vs `baseline_lr1e5`: −3.0 (p = 0.33). Round 2 reported +2.0 for the lr 2e-5 pair on 50 scenes (p = 0.74). That did not hold up: on the 50 new scenes (episodes 50–99) alone, the pair is −5.3.
- **At low learning rates the methods consistently do worse on insert peg.** [100] −13 points at lr 2e-5 (p = 0.060) and −17 at lr 1e-5 (p = 0.009), against small, non-significant gains on sort shape (+5 and +7). p = 0.009 is the only nominal p < 0.05 among round 3's 36 tests on 100 scenes, and it does **not survive a multiple-comparison correction** (Holm over the 8 matched-pair tests: adjusted p = 0.076). Still, the direction is the same at both learning rates and in both halves of the test set.
- **lr 1e-5 is no better than lr 2e-5.** [100] Baseline +1.7 (p = 0.60), part sampling + zoom +0.3 (p = 1.00).
- **With a gentle learning rate the baseline shows no fine-tuning regression.** [100] `baseline_lr2e5` ties the released checkpoint (0.0, p = 1.00) and `baseline_lr1e5` is +1.7 (p = 0.60). Round 2's −4 for `baseline_lr2e5` was partly a property of episodes 0–49, where the released checkpoint did unusually well (65% there vs 61% on episodes 50–99). At lr 1e-4 the regression is real: fine-tuning drops the released model from 65% to 51% (−14, p = 0.001), and the lr 2e-5 baseline is significantly better than the lr 1e-4 one (+10, p = 0.008).
- **Against the matched baseline at lr 1e-4, every method is ahead, but none significantly.** Pooled gains: part-aware sampling +5.3 points (p = 0.22), part zoom +3.3 (p = 0.50), both +5.3 (p = 0.26), mostly on insert peg (+8 to +12). At lr 2e-5 and 1e-5 the gap disappears or reverses (see above). So the lr 1e-4 "gain" most likely reflects the methods partly compensating for a poorly tuned recipe, not a genuine improvement.
- **Applied zero-shot to the released weights, the methods do not help.** Part sampling −3.3 (p = 0.38) and part zoom −6.0 (p = 0.14), both not significant. [100] Zero-shot part sampling is level with the released checkpoint (+0.3, p = 1.00).
- **Focused zoom beats random-region zoom, but there is no evidence that focusing on the *part* beats focusing on the whole object.** Pooled success: whole-object zoom 58%, part zoom 55%, random-region zoom 49%. Only object vs random is significant (+9.3, p = 0.029). Part vs random is +6.0 (p = 0.19). Part vs object is −3.3 (p = 0.54).
- **Offline, zoom clearly lowers the position error of interaction keyframes, but this does not carry over to closed loop.** Pooled error at lr 1e-4: both 0.35 cm vs baseline 0.57 cm, with a paired bootstrap CI that excludes 0. On insert peg the error falls from 0.63 to 0.23 cm (lr 1e-4) and from 0.54 to 0.27 cm (lr 1e-5). Yet `both_lr1e5` is 17 points *worse* than `baseline_lr1e5` on insert peg in closed loop. A possible explanation: the zoom models have about twice the interaction-keyframe rotation error on insert peg (5.5° vs 2.7° at lr 1e-5). The effect also fades once region localisation is off by more than about 1 cm (see the sweeps).
- **[yaw] Grasp yaw strongly predicts insert-peg success, but the zoom models do not grasp with better yaw.** Pooled over 4 models, insert succeeds in 63% of episodes where the ring was grasped within ±11° of a demo-equivalent yaw, vs 19% otherwise (p < 0.001; significant for every model). For the matched pair, `both_lr1e5`'s grasp yaw is slightly *worse* than `baseline_lr1e5`'s (median 8.9° vs 7.4°; normalised error +0.04, p = 0.08). Whole-object zoom (`zoom_object`) grasps the ring with much worse yaw than every other model (median 12.5°, p ≤ 0.003) and succeeds on only 26% of insert scenes. It is the only model here trained at lr 1e-4, so this is **confounded with the training recipe** and cannot be attributed to whole-object zoom.
- **[yaw] Run-to-run variation is large, and round 3's only nominally significant result did not replicate.** Re-running the same models on the same scenes gives the same outcome in only 73–91% of episodes, even on insert peg, where scenes rebuild exactly. The lr 1e-5 pair's insert-peg gap was −17 points in round 3 (p = 0.009, not significant after correction); in this rerun it is −6 (p = 0.41).
- **[r5] Neither of Ishita's zoom changes helps.** Adding the fine zoom tokens to the full-scene cross-attention (`zoom_xattn`) is harmless at the start (≤2.2% change on released weights) and changes nothing significant after training: +6 points vs `both_lr1e5` on both tasks (p ≥ 0.26), with the same grasp yaw. The phase rule (zoom on the object while open, the target once closed; `grasp_zoom_xattn`) makes predicted grasp yaw worse offline (insert +94% vs `zoom_xattn`, p < 0.001) and executed insert grasp yaw worse than both baseline seeds (p ≤ 0.031), with no success change (−1 and −2 points). A second baseline seed differs from the first by +2 and −7 points, which is as large as any method difference.
- **[r6a] The grasp-yaw error is made at the approach, and the policy's own features already contain the angle.**
  - **Oracle:** with `baseline_lr1e5`, making the yaw exact at the approach (pre-grasp) keypose raises insert-peg success from 56% to **80%** (+24, p < 0.001; same-session control). Making it exact at the closing keypose gives **75%** (+19, p = 0.001). On sort shape the gains are small and not significant (+7 and +4).
  - **Copying:** the policy copies the hover yaw at the grasp step. In 7 models' closed-loop logs the grasp yaw follows the approach yaw with circular correlation 0.84–0.99 and slope ≈ 1. Offline, the approach keypose predicted from kf 0 is off by 10.4° (insert) and 12.0° (sort), while the grasp step is off by 0.8° and 1.0°. Rounds 4–5's offline grasp-yaw metric measured the easy step.
  - **Probe:** at kf 0 a linear probe reads the ring's yaw from the policy's own CLIP tokens to 3.4° on insert (SAM2: 2.5°; difference not significant). The encoder is not the bottleneck; the policy does not use what its tokens contain.
- **[r6b] Training on wrong-yaw hovers does not stop the copying; reading the angle out of the policy's own tokens fixes insert peg.**
  - **De-copying:** copy slope 0.98 on val and 1.00 on the de-copy models' own training hovers (baselines 0.98–1.00), and closed loop is unchanged (−1.0 insert, −1.5 sort; p ≥ 0.74). The policy is not relative and the gripper history's rotation is not an input at all, so the copy is visual.
  - **Probe-guided approach:** setting the approach yaw from a linear probe on the kf-0 CLIP-coarse tokens raises insert peg to **78%** (+22 vs 56%, p < 0.001; approach oracle 80%). It also gives 80% with the box shifted by 1 cm, 78% at 2 cm, **76% with no object box** (tokens within 12 cm of the policy's own predicted approach) and **80% on the second training seed** (+26). Sort shape is unchanged (46%).
- **Cost is small.** On an idle T4, part sampling adds 9% to the time per step, zoom adds 1% and both add 8% (1.86 → 2.01 s/step). Peak GPU memory is unchanged.

![success rates](figs/success_rates.png)

*Figure: closed-loop success per task and variant on the 50-scene main test set (episodes 0–49), with Wilson 95% CIs. The dashed line is the released checkpoint. The 100-scene results are in the round-3 section below. Regenerate with `python partzoom/make_fig.py`.*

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
- **Offline position accuracy and closed-loop success point in opposite directions on insert peg.** The zoom model is twice as accurate in position there, yet 17 points worse in closed loop on 100 scenes. Its insert-peg interaction rotation error is twice the baseline's (5.5° vs 2.7°), and the same pattern holds at lr 2e-5 (5.5° vs 4.0°) and lr 1e-4 (3.4° vs 2.3°, `tables.md`). Together with the yaw failures seen in §8, this suggests insertion fails on rotation, not position, and that the zoom tokens trade some rotation accuracy for position accuracy. **This is a hypothesis; round 3 did not test it.**

### R3.4 What round 3 changes in the round 1–2 conclusions

- "The released checkpoint is the best configuration" still holds in the sense that nothing beats it. On 100 scenes, though, it is statistically tied with every gently fine-tuned model and with zero-shot part sampling, and `baseline_lr1e5` is nominally 1.7 points ahead.
- "`both_lr2e5` is the best fine-tuned model" no longer holds. On 100 scenes it is the lowest of the six (61%), and `baseline_lr1e5` is the highest (65%). None of these differences is significant.
- "+2 for the methods over the matched baseline at lr 2e-5" becomes −1.7 on 100 scenes. At lr 1e-5 it is −3.0. The methods have no detectable benefit once the baseline is trained gently, and on insert peg they appear to hurt.
- "lr 2e-5 largely fixes the regression (−4 remaining)": on 100 scenes the remaining gap is 0.0 for `baseline_lr2e5` and +1.7 for `baseline_lr1e5`. For FPS baselines, the regression is fully gone. The insert-peg deficit remains only for the part sampling + zoom models (−11 and −9 vs released).
- The lr 1e-4 results, the zoom-control comparisons, the sweeps and the benchmark were not re-run in round 3. They still rest on 50 scenes per task.

## Round 4: grasp yaw (insert peg and sort shape, 100 scenes)

**Question.** Round 3 suggested that the zoom models fail insert peg on rotation, not position (R3, untested hypothesis). Round 4 measures one concrete rotation quantity in closed loop: how well the gripper's yaw matches the object's yaw when it grasps.

**Metric** (`code/partzoom/grasp_metrics.py`, `eval_rollouts.py --grasp_metrics 1`):
- **When:** at every step where the gripper goes from open to closed, using the simulator's actual tip pose.
- **Reference:** the task's own demonstration grasp frame, rigidly attached to the object: `waypoint1` on the square ring, `<shape>_grasp_point` on each sort shape.
- **Error:** the twist about the vertical axis between the two frames, taken modulo symmetry, P = 360°/lcm(n, 2), where n is the object's rotational symmetry (measured from the meshes) and 2 is the parallel gripper's. So P is 90° for the ring and cube, 60° for the prism, 36° for the star and 180° for the moon. The cylinder has no yaw and is excluded.
- **Headline statistic:** the error at the first grasp that actually holds the target. *Aligned* = |error| ≤ P/8.
- **Validation:** applied to expert demos, the error is 0.0 ± 0.4° for the ring, prism and cube and ≤2.3° for the star (apart from one star that tipped over, 22° tilt, 6.7°). The moon has a consistent +5.7° in-hand offset because the closing fingers turn it (`grasp_yaw.md` §2b).
- **Executed vs predicted:** the executed grasp yaw matches the predicted grasp keypose's yaw (median difference 0.004°; above 1° in 0.3% of 729 grasps), so the metric measures the policy's prediction, not the planner.

**Runs.** `released` (the released 18-task checkpoint), `baseline_lr1e5` and `both_lr1e5` (the matched lr 1e-5 pair), and `zoom_object`. **`zoom_object` was fine-tuned at lr 1e-4** (the round-1/2 recipe, where fine-tuning alone costs about 14 points) and its lr 1e-4 FPS baseline was not run in this round, so **every difference between `zoom_object` and the other three models is confounded with the training recipe**. Test episodes 0–99 of insert peg and sort shape; same protocol as round 3 (`--max_steps 12`, seed 0). That is 800 episodes in 3 h 35 min on the T4 with 2 parallel workers (`code/partzoom/tmux/yaw_eval.sh`). Per-episode files are in `results/rollouts_yaw/`. Each record also stores every shape's initial pose, which is how the sort-cylinder drift was measured.

### R4.1 Grasp yaw

| model | insert peg: median abs error | insert: aligned | sort shape: median abs error | sort: aligned |
|---|---|---|---|---|
| `released` | 8.8° | 65% (64/99) | 11.2° | 38% (30/78) |
| `baseline_lr1e5` | 7.4° | 64% (64/100) | 9.7° | 53% (39/74) |
| `both_lr1e5` | 8.9° | 60% (60/100) | 14.3° | 37% (27/73) |
| `zoom_object` (lr 1e-4†) | 12.5° | 41% (41/100) | 13.3° | 41% (31/75) |

† Trained at lr 1e-4, unlike the other fine-tuned models; differences from the others are confounded with the recipe. Sort counts are grasps that held a yaw-defined target. Tilt at grasp is below 0.5° (median) for every model, so the grasps are top-down and yaw is the only free rotation. Of the sort shapes, the prism is the hardest to align (9–27% aligned) and the cube the easiest (52–86%).

- **Matched pair:** `both_lr1e5` minus `baseline_lr1e5` normalised error is +0.037 on insert [−0.007, +0.082], Wilcoxon p = 0.078, and +0.032 on sort (p = 0.31). Part sampling + part zoom does not improve grasp yaw. If anything it is slightly worse.
- **`zoom_object` (lr 1e-4)** is worse than each of the other three models on insert (+0.11 to +0.15 normalised error, p ≤ 0.003), but not on sort. Because of its lr 1e-4 recipe, this cannot be attributed to whole-object zoom.
- **Reproducible:** scoring the earlier runs' predicted grasp keyposes on the same insert scenes gives the same yaw distributions (p = 0.06–0.74, `grasp_yaw.md` §2c). The yaw differences between models are properties of the models, not of this run.

### R4.2 Yaw at grasp and success

| task | success if aligned | success if not aligned | Fisher p |
|---|---|---|---|
| insert peg (4 models pooled) | 63% (145/229) | 19% (32/170) | < 0.001 |
| sort shape (4 models pooled) | 49% (62/127) | 33% (57/173) | 0.006 |

On insert peg the association holds for every model separately (p ≤ 0.007). On sort shape it is significant only for `released` (p = 0.016). This is an association: the policy may misalign on harder scenes for other reasons. It is still consistent with round 3's hypothesis that insert-peg failures are largely rotation failures. However, grasp yaw does not explain the zoom models' insert-peg deficit: the matched pair's grasp-yaw difference is small and not significant.

### R4.3 Success in this rerun, and run-to-run variation

| model | insert peg | sort shape | sort, cylinder-target episodes excluded (n = 83) |
|---|---|---|---|
| `released` | 53% | 41% | 34% |
| `baseline_lr1e5` | 52% | 46% | 40% |
| `both_lr1e5` | 46% | 40% | 33% |
| `zoom_object` (lr 1e-4†) | 26% | 43% | 37% |

- **Rerun agreement:** the same model on the same seeds reproduces the round-3 (or round-2) outcome in 73–91% of episodes. That includes insert peg, whose scenes rebuild exactly, so a large share of closed-loop variation comes from outside the scene. The source was not isolated; candidates are GPU inference and the sampling-based motion planner.
- **The matched pair's insert-peg gap:** −17 points in round 3 (59% vs 42%, p = 0.009, Holm-adjusted 0.076). In this rerun it is −6 (52% vs 46%, McNemar p = 0.41). The direction is the same, but the size was not reproduced. Round 3's reading ("on insert peg they appear to hurt") should be treated as weak evidence.
- **`zoom_object` (lr 1e-4) insert peg:** 26% here vs 44% on episodes 0–49 in round 2. On those 50 episodes the two runs differ by 22 vs 17 successes (McNemar p = 0.27); episodes 50–99 are much harder for it (9/50).
- **Cylinder sensitivity:** excluding the 17 cylinder-target sort episodes changes no paired sort comparison by more than 2 points, and none becomes significant (`grasp_yaw.md` §4).

## Round 5: grasp-phase zoom and zoom-to-cross-attention (2026-11-26)

**Question.** Round 4 found that grasp yaw predicts insert-peg success but that Harsh's zoom does not improve it. Round 5 tests two changes to the zoom (Ishita's method):
1. **Phase rule** (`--zoom_phase 1`): zoom only on the object to grasp while the gripper is open (region 0) and only on the target once it is closed (region 1), instead of both regions always. Coarse part-aware selection still uses both regions.
2. **Zoom → cross-attention** (`--zoom_xattn 1`): the fine crop tokens are also appended to the full-scene context that the prediction head's cross-attention reads (`diffuser_actor.py:580-590`), not only to the 819-token self-attention. All crop tokens are added: 4096 → 6144 keys, or 5120 with the phase rule. There are no new parameters.

**Code** (`code/partzoom/model.py`, `main_partzoom.py`, `eval_rollouts.py`, `offline_eval.py`). Both flags default to 0, and with both off the predictions are bit-identical to the round-4 code (`check_r5_model.py`, reference outputs in `logs/r5/checks/`). The gripper-open flag is passed explicitly, because `DiffuserActor.forward` drops it.

**Runs.**
- **Models.** Three models, all with `baseline_lr1e5`'s exact recipe (lr 1e-5, 4000 iterations, batch 4, same data, fine-tuned from the released checkpoint):
  - `grasp_zoom_xattn` = part-aware + zoom + both changes;
  - `zoom_xattn` = part-aware + zoom + cross-attention only;
  - `baseline_lr1e5_s1` = the FPS baseline with training seed 1 (Harsh's run is seed 0).
- **Pairs.** `zoom_xattn` vs `both_lr1e5` isolates the cross-attention change. `grasp_zoom_xattn` vs `zoom_xattn` isolates the phase rule. `baseline_lr1e5_s1` vs `baseline_lr1e5` gives the noise floor.
- **Timing.** Training took 2.2 h, 2.5 h and 1.9 h on the T4 (`code/partzoom/tmux/r5_train.sh`). Each model then got an offline val eval with predicted-grasp yaw. The closed loop used the round-4 protocol on insert peg and sort shape, test episodes 0–99 (`--max_steps 12`, seed 0, `--grasp_metrics 1`): 600 episodes in 2 h 40 min with 2 workers (`tmux/r5_eval.sh`).
- **Comparison and files.** Harsh's `baseline_lr1e5` and `both_lr1e5` are compared through their round-4 rollouts. Tables: `results/r5_disruption.md`, `results/r5_val_grasp_yaw.md` (`val_grasp_yaw.py`) and `results/r5_closed_loop.md` (`r5_summary.py`). Raw files: `results/offline_r5/` and `results/rollouts_r5/`. Logs: `logs/r5/`. Checkpoints stay in `code/train_logs/partzoom_r5/` and are not packaged.

### R5.1 Starting disruption (released weights, no training)

Before training, the four zoom configurations were run offline on the released checkpoint. Insert and sort val, 2 seeds, matched inputs.
- **Cross-attention:** adding the fine tokens changes position, rotation and grasp-yaw error by at most ±2.2%. That is below the agreed 20% threshold, so no gate was added.
- **Phase rule:** this is the disruptive change on its own. Rotation error rises 16% on insert and 38% on sort, and val grasp-yaw error goes from 1.1° to 5.0° on insert and from 1.9° to 6.6° on sort.

### R5.2 Val grasp yaw after training (offline, predicted vs demo grasp)

| model | insert: mean / median abs (°) | insert aligned | sort: mean / median abs (°) | sort aligned | val rot_l1<0.025 at 4000 it |
|---|---|---|---|---|---|
| `baseline_lr1e5` | 0.8 / 0.7 | 40/40 | 1.0 / 1.0 | 34/34 | 0.72 |
| `baseline_lr1e5_s1` | 0.9 / 0.7 | 40/40 | 0.9 / 0.6 | 34/34 | 0.68 |
| `both_lr1e5` | 1.3 / 0.9 | 40/40 | 1.8 / 1.6 | 34/34 | 0.60 |
| `zoom_xattn` | 1.2 / 0.6 | 40/40 | 2.2 / 1.8 | 34/34 | 0.53 |
| `grasp_zoom_xattn` | 2.3 / 1.7 | 39/40 | 3.1 / 2.2 | 32/34 | 0.50 |

40 insert and 34 sort grasp keyframes per model (2 seeds × 20 and 17 episodes; cylinder excluded).
- **Seeds:** the two baseline seeds agree within 3% on grasp yaw (p ≥ 0.8).
- **Phase rule:** it makes predicted grasp yaw worse than `zoom_xattn` on insert (+94% mean, Wilcoxon p < 0.001) and on sort (+37%, p = 0.10). Against `both_lr1e5` it is worse on both (+73%, p = 0.008, and +67%, p = 0.005). Training only partly recovers from the starting disruption.
- **Cross-attention:** no clear effect vs `both_lr1e5` (insert −11%, p = 0.36; sort +21%, p = 0.07).
- **Zoom in general:** all zoom models have worse val grasp yaw and rotation accuracy than the FPS baseline, and better mean position on insert (0.17–0.20 cm vs 0.34–0.36 cm).
- **Scale:** val grasp-yaw errors are a few degrees, an order of magnitude below the closed-loop errors (R5.3).

### R5.3 Closed loop (100 scenes per task)

| model | insert peg | sort shape | sort, cylinder excluded (n = 83) | insert: median grasp yaw, aligned | sort: median grasp yaw, aligned |
|---|---|---|---|---|---|
| `baseline_lr1e5` (round-4 run) | 52% | 46% | 40% | 7.4°, 64% | 9.7°, 53% |
| `baseline_lr1e5_s1` | 54% | 39% | 33% | 7.4°, 68% | 12.2°, 42% |
| `both_lr1e5` (round-4 run) | 46% | 40% | 33% | 8.9°, 60% | 14.3°, 37% |
| `zoom_xattn` | 52% | 46% | 37% | 7.5°, 62% | 15.4°, 35% |
| `grasp_zoom_xattn` | 51% | 44% | 35% | 9.6°, 58% | 13.9°, 36% |

- **No success difference is significant** (exact McNemar, `r5_closed_loop.md` §3):
  - cross-attention change (`zoom_xattn` vs `both_lr1e5`): +6 points on insert (p = 0.35) and +6 on sort (p = 0.26);
  - phase rule (`grasp_zoom_xattn` vs `zoom_xattn`): −1 (p = 1.0) and −2 (p = 0.82);
  - both changes vs `both_lr1e5`: +5 (p = 0.52) and +4 (p = 0.50);
  - vs either baseline seed: every difference is within ±7 points.
- **Noise floor:** the two baseline seeds differ by +2 on insert and −7 on sort (p = 0.17), as much as any method difference here.
- **Executed grasp yaw:** neither change improves it. The phase-rule model has the worst insert grasp yaw (normalised error +0.048 vs `baseline_lr1e5`, p = 0.031; +0.068 vs `baseline_lr1e5_s1`, p = 0.004), matching R5.2. It is not significantly different from `zoom_xattn` (+0.026, p = 0.17).
- **Yaw still predicts insert success** for every model: 62–69% success if aligned vs 15–33% if not, p ≤ 0.007.
- **Caveat:** round-4 references and round-5 models are different runs, and the same-checkpoint rerun agreement is 73–91% (R4.3). Differences of up to ~10 points between single runs are within noise.

**Reading.** Feeding the fine tokens into the cross-attention costs nothing and changes nothing measurable. The phase rule makes predicted grasp yaw worse offline and in closed loop on insert, without a success gain. Neither change closes the rotation gap between the zoom models and the FPS baseline.

## Round 6a: yaw diagnostics (2026-11-26, no training)

**Question.** Rounds 4–5 showed that grasp yaw predicts insert-peg success but that no zoom variant improves it. Round 6a asks three things, without training:
1. Does fixing yaw causally raise success?
2. Where is the yaw error made?
3. Is the object's angle in the encoder features at all?

**Code.**
- `eval_rollouts.py --oracle_grasp_yaw` uses `GraspTracker.oracle_fix`, which rotates the predicted keypose about the object's live grasp frame by minus its symmetry-wrapped yaw error. Position and tilt stay the model's; cylinder targets are never corrected.
  - Mode 1 applies it at the closing keypose.
  - Mode 2 applies it at the open keyposes before the target is first held (the approach).
- `offline_eval.py` adds pre-grasp rows (the prediction from kf 0).
- `approach_yaw.py`, `diag_summary.py` and `probe_yaw.py` make the tables.
- The SAM2 encoder is vendored in `code/partzoom/third_party/sam2/` (Apache-2.0; explicit attention for torch 1.13; see its README).
- Runs: `tmux/diag_eval.sh` (6 closed-loop jobs, 2 workers, 2 h 50 min) and `tmux/diag_offline.sh` (offline val, 5 lr-1e-5 models).
- Raw files: `results/rollouts_diag/`, `results/offline_diag/`. Logs: `logs/diag/`.

### R6a.1 Oracle grasp yaw in closed loop (`baseline_lr1e5`, test episodes 0–99, `results/diag_oracle_yaw.md`)

| condition | insert peg | sort shape | sort, no cylinder (n = 83) | insert: executed median grasp yaw, aligned | sort: executed median grasp yaw, aligned |
|---|---|---|---|---|---|
| control (no oracle, this session) | 56% | 46% | 40% | 6.5°, 67% | 9.9°, 46% |
| round-4 run (no oracle) | 52% | 46% | 40% | 7.4°, 64% | 9.7°, 53% |
| oracle at the closing keypose | **75%** | 50% | 47% | 0.0°, 98% | 0.0°, 100% |
| oracle at the approach | **80%** | 53% | 51% | 0.6°, 100% | 0.9°, 99% |

- **Paired against the control** (exact McNemar):
  - closing-step oracle: +19 on insert (25/6, p = 0.001), +4 on sort (p = 0.48);
  - approach oracle: +24 on insert (30/6, p < 0.001), +7 on sort (p = 0.23), +11 on sort without cylinder (p = 0.078);
  - approach vs closing-step oracle: +5 on insert (p = 0.30).
- **Run-to-run noise:** the control vs round 4 differ by +4 and 0 points.
- **Where the insert gain comes from:** episodes whose control grasp was misaligned go from 24% to 70% (closing-step oracle) and 82% (approach oracle). Already-aligned episodes go from 72% to about 78%.
- **Sort shape:** misaligned episodes stay at 39–44% even with exact yaw, and every sort failure is a timeout. Yaw is not what limits sort shape.
- **Approach oracle:** the model's own closing keypose lands within 0.6° (insert) and 0.9° (sort) of the corrected approach yaw. Correcting only the approach therefore fixes the grasp, which is direct evidence of copying.

### R6a.2 The yaw error is made at the approach (`results/diag_approach_yaw.md`)

- **Closed loop, existing round 4–5 logs, 7 models:**
  - The executed approach (pre-grasp) yaw error and the grasp yaw error have circular correlation 0.84–0.99 and slope ≈ 1.
  - The median yaw change at the grasp step is 0.7–2.7°.
  - For `baseline_lr1e5`, 33 of 36 (insert) and 35 of 35 (sort) grasp-time misalignments were already present at the approach.
- **Offline val** (mean abs yaw error vs the demo grasp, 95% bootstrap CI over episodes):

| model | insert: approach from kf 0 | insert: grasp step | sort: approach from kf 0 | sort: grasp step |
|---|---|---|---|---|
| `baseline_lr1e5` | 10.4° [7.4, 13.7] | 0.8° | 12.0° [9.0, 15.6] | 1.0° |
| `baseline_lr1e5_s1` | 9.8° [6.6, 13.7] | 0.9° | 14.0° [10.0, 18.9] | 0.9° |
| `both_lr1e5` | 10.3° [7.0, 14.2] | 1.3° | 16.2° [11.6, 22.4] | 1.8° |
| `zoom_xattn` | 9.3° [6.4, 12.9] | 1.2° | 16.6° [12.5, 22.4] | 2.2° |
| `grasp_zoom_xattn` | 10.5° [7.3, 14.1] | 2.3° | 17.6° [12.5, 23.9] | 3.1° |

- **What the offline errors show:**
  - In the demos the pre-grasp hover is already at the grasp yaw (0.08°). The grasp step is therefore easy offline: the gripper's current yaw is the answer.
  - The kf-0 approach error matches the closed-loop grasp error (`baseline_lr1e5`: 10.4° mean / 8.6° median offline vs 7.4° median closed loop on insert).
  - On insert the zoom models' approach error equals the baseline's. On sort it is higher (16–18° vs 12–14°).

### R6a.3 Linear probe: is the object's angle in the features? (`results/diag_probe_yaw.md`)

**Setup.**
- **Features:** frozen encoders, pooled over tokens inside the grasped object's box (+1 cm).
- **Fit:** ridge regression to sin/cos(2πθ/P), fit on train (100 insert, 80 sort episodes without cylinder), tested on val (20, 17), with 95% bootstrap CIs over val episodes. Also 5-fold CV over train ∪ val.
- **Headline keyframe:** kf 0, the observation the approach is predicted from.

| keyframe 0 | insert peg (mean abs err) | sort shape (mean abs err) |
|---|---|---|
| **CLIP coarse** (the policy's own tokens, `baseline_lr1e5`) | **3.4°** [2.5, 4.4] (CV 2.5°) | **9.7°** [5.2, 16.3] (CV 11.7°) |
| **CLIP zoom** (128-px crops of the object box) | **3.6°** [2.7, 4.6] (CV 2.6°) | **9.1°** [6.5, 11.8] (CV 9.4°) |
| **SAM2 zoom** (Hiera-B+ multi-scale, same crops at 256 px) | **2.5°** [1.6, 3.8] (CV 2.3°) | **9.0°** [6.5, 11.5] (CV 13.2°) |
| SAM2Act (RLBench LoRA) zoom | 2.1° [1.5, 2.8] | 10.0° [6.9, 13.3] |
| CLIP zoom / SAM2 zoom, 8 angular sectors | 1.3° / 1.0° | 7.3° / 7.7° |
| policy's own approach error (offline, same val demos) | 10.4° | 12.0° |
| controls: box extents / geometry only / shuffled labels | 9.8° / 17.7° / 22.6° | 12.5° / 16.8° / 17.0° |

- **SAM2 − CLIP zoom (paired):** −1.1° [−2.4, +0.3] on insert and 0.0° [−2.3, +2.6] on sort. With sector pooling, −0.3° [−0.9, +0.3] on insert.
- **Resolution:** CLIP zoom − CLIP coarse is +0.2° [−1.0, +1.5] on insert, so zoom resolution does not add angle information either.
- **Pre-grasp keyframe** (secondary, because the hovering gripper is visible): 1.8° (CLIP coarse) and 1.7° (SAM2) on insert. CLIP zoom is worse there (6.5°), where the gripper fills the crop.
- **Caveat:** SAM2 runs at 256 px, while it was trained at 1024 px. Its stride-8 maps show the periodic stripes of Hiera's windowed position embedding (`figs/probe_sam2_pca.png`).

**Reading (rule stated before running).** At kf 0 on insert, all three encoders give the ring's yaw linearly to 2–4°, three times better than the policy's own approach (10.4°). SAM2 is not significantly better than CLIP, and zoom is not better than coarse. **Neither the encoder nor the resolution is the bottleneck: the policy has the angle in its tokens and does not use it.** At the grasp step it copies the hovering gripper's yaw, a perfect shortcut in the demos. The next step is therefore to remove the shortcut (round 6b, "de-copying"), not to change the encoder. On sort shape all probes sit near 9–10° (normalised 0.3) and yaw is not the main failure (R6a.1).

## Round 6b: de-copying and the probe-guided approach (2026-11-27)

**Question.** Round 6a showed that insert-peg grasps inherit the approach (hover) yaw: the policy copies it at the grasp step, while its own kf-0 tokens hold the ring's angle to 3.4°. Round 6b tests two fixes:
1. **De-copying (training):** remove the shortcut by adding grasp-step samples whose hover yaw is wrong while the target stays the demo grasp.
2. **Probe-guided approach (no training):** set the approach yaw from a linear probe on the policy's own kf-0 tokens.

**Code.**
- `perturb_hover.py` re-renders the insert-peg pre-grasp hover rotated by δ about the gripper axis, kinematically (IK, no physics step).
  - The arm configuration is matched to the packaged δ = 0 frame, which leaves a 0.15–0.7% point-cloud mismatch.
  - Train: 100 episodes × 8 stratified offsets in ±25° plus δ = 0, 897 samples. Val: 20 episodes × 11 offsets in {0, ±5, …, ±25}, 220 samples. Every sample is within 0.04° of its target δ (4.2 GB, `code/data/partzoom_decopy/`, not in git).
- `main_partzoom.py --extra_dataset --extra_prob 0.25` appends one such frame to a train item with probability 0.25. Its history is [kf0, kf0, hover] and its target is the demo grasp.
- `decopy_lr1e5` and `decopy_lr1e5_s1` use `baseline_lr1e5`'s recipe (lr 1e-5, 4000 it, batch 4, FPS tokens, from the released checkpoint), plus this stream, with training seeds 0 and 1.
- `decopy_eval.py` measures the **copy slope**: the OLS slope of the predicted grasp-yaw error on the hover yaw error. 1 means it copies the hover, 0 means it corrects it.
- `eval_rollouts.py --oracle_grasp_yaw 3` is the probe-guided approach. It works like the round-6a approach oracle, but the reference yaw is the probe's estimate `Rx(180)·Rz(θ_probe)`, made once from the first observation.
- `probe_yaw.py export` fits the probe on train only (ridge to sin/cos(2πθ/90°)). Val error is 3.39°.
- Queues: `tmux/r6_train.sh`, `r6_eval.sh`, `pg_eval.sh`, `copy_base.sh`, `copy_train.sh`, `probe_var.sh`, `pg_robust.sh`. Raw files are in `results/{rollouts_r6, rollouts_r6_robust, offline_r6, perturbed_r6, perturbed_train_r6, probe_var_r6}/`; logs are in `logs/r6/`.

### R6b.1 Copy slope (`results/r6_copy_slope.md`, `results/r6_copy_slope_train.md`)

| model | val hovers: copy slope [95% CI] | val: abs grasp error with the hover 20° off | own training hovers: copy slope |
|---|---|---|---|
| `baseline_lr1e5` | 0.99 [0.97, 1.00] | 19.6° | 1.00 [0.98, 1.02] |
| `baseline_lr1e5_s1` | 0.98 [0.96, 1.00] | 19.4° | – |
| `decopy_lr1e5` | 0.98 [0.96, 1.00] | 19.4° | 1.00 [0.98, 1.02] |
| `decopy_lr1e5_s1` | 0.98 [0.97, 1.00] | 19.6° | 1.00 [0.98, 1.02] |

- **The copying is direct and total.** Offset the hover by δ and the predicted grasp is off by δ, for every model. At δ = 0 the error is 0.7–1.0°.
- **The de-copy models did not fit their own training samples.** On 268 of the 897 hovers they were trained on (first 30 episodes, 1 seed), the slope is 1.00, the same as `baseline_lr1e5`, which never saw them. So this is a fitting failure, not a generalisation failure.

### R6b.2 Why: the copying is visual, not a relative-action shortcut

- **The policy is not relative.** `relative=False`; it predicts absolute positions and absolute 6D rotations, sampled from pure noise (no start-pose conditioning).
- **The gripper history's rotation is not an input at all.** `Encoder._encode_gripper` uses only `gripper[..., :3]` (positions, for the rotary encoding of learned gripper queries).
  - Numerical check: with the observation and noise fixed, rotating the whole history by 20° leaves the prediction bit-identical (max difference 0.0).
- **So the policy reads the hover yaw from the observation**, i.e. the gripper fingers in the point cloud and the wrist camera, which rotates with the gripper.
- **The loader was checked.** With p = 1 an item gains exactly one extra frame with target = demo grasp, history [kf0, kf0, hover] and the same camera order. The extra frames therefore reached the loss.
- **Dose:** at p = 0.25 that is about one extra frame per batch (4 items of up to 5 keyframes), so about 4.5 visits per sample over 4000 steps at lr 1e-5. That was not enough to move the visual shortcut even on the training samples.
- **Untested:** a larger dose (p, steps or lr). This round shows that this dose does nothing, not that de-copying by data is impossible.

### R6b.3 Offline approach and grasp step (`results/r6_offline_approach.md`)

Mean abs yaw error vs the demo grasp, val (2 seeds per episode), [95% CI] / median:

| model | insert: approach from kf 0 | insert: grasp step | sort: approach from kf 0 | sort: grasp step |
|---|---|---|---|---|
| `baseline_lr1e5` | 10.4° [7.5, 13.8] / 8.6 | 0.8° | 12.0° [9.0, 15.7] / 11.3 | 1.0° |
| `baseline_lr1e5_s1` | 9.8° [6.6, 13.6] / 7.5 | 0.9° | 14.0° [10.0, 19.0] / 10.4 | 0.9° |
| `decopy_lr1e5` | 10.2° [7.2, 13.8] / 8.1 | 0.9° | 16.7° [10.6, 25.0] / 13.3 | 1.2° |
| `decopy_lr1e5_s1` | 9.3° [6.7, 12.3] / 7.4 | 0.9° | 13.9° [10.0, 19.0] / 11.8 | 1.1° |

The approach error is unchanged, as expected: the extra data only touches the grasp step.

### R6b.4 Closed loop (`results/r6_closed_loop.md`, test episodes 0–99)

| run | insert peg | sort shape | sort, no cylinder |
|---|---|---|---|
| control (`baseline_lr1e5`, round 6a) | 56% | 46% | 40% |
| `baseline_lr1e5_s1` (round 5) | 54% | 39% | 33% |
| `decopy_lr1e5` | 55% | 41% | 35% |
| `decopy_lr1e5_s1` | 53% | 41% | 36% |
| **probe-guided approach** (`baseline_lr1e5`) | **78%** | 46% | 41% |
| closing-step oracle (round 6a): **expected ceiling for de-copying** | 75% | 50% | 47% |
| approach oracle (round 6a): ceiling for the probe-guided approach | 80% | 53% | 51% |

**De-copying.**
- **vs the baseline**, pooling the 2 seeds (seed 0 vs `control`, seed 1 vs `baseline_lr1e5_s1`): −1.0 points on insert (30/32, p = 0.90) and −1.5 on sort (17/20, p = 0.74).
- **vs its ceiling:** 21 points below the closing-step oracle on insert (p < 0.001).
- **Executed grasp yaw still follows the approach:** median Δ is 0.8–1.1°, with circular correlation 0.98–0.99.
- **One slope looks different but isn't evidence:** the grasp-on-approach slope is 0.79 for `decopy_lr1e5` on insert, but 0.99 for seed 1, and its offline copy slope is 0.98.

**Probe-guided approach.**
- **Insert:**
  - vs control: +22 points (25/3, p < 0.001); vs round 4's run of the same checkpoint, +26.
  - vs the approach oracle: −2 (5/7, p = 0.77), i.e. **92% of the oracle's headroom**.
  - The probe's closed-loop error is 1.6° median, all 100 approaches are aligned, and the executed grasp yaw is 1.8° median.
  - The model's grasp step then copies the corrected approach: Δ = 7.3° median, which is the size of the removed error.
- **Sort:**
  - +0 points (7/7, p = 1.0).
  - The probe is good on cube (4.5° median) and star (6.9°) but poor on moon (18.4°) and triangular prism (16.7°, success 1/23).
  - As in round 6a, yaw is not what limits sort.

### R6b.5 Probe-guided approach: robustness (`results/r6_probe_robust.md`, `results/r6_probe_variants_*.md`; insert peg)

| run | condition | success | vs its control | vs clean box (78%) | approach yaw error, median / mean (°) | aligned ≤ 11.25° |
|---|---|---|---|---|---|---|
| clean box (R6b.4) | padded oracle object box | 78% | +22 (p < 0.001) | – | 1.6 / 2.0 | 100% |
| `noise1` | box shifted by N(0, 1 cm) per axis | **80%** | +24 (29/5, p < 0.001) | +2 (8/6, p = 0.79) | 2.2 / 2.4 | 100% |
| `noise2` | box shifted by N(0, 2 cm) per axis | **78%** | +22 (25/3, p < 0.001) | +0 (5/5, p = 1.0) | 3.1 / 3.5 | 96% |
| `all` | no box: mean of all 4096 coarse tokens (probe refit) | 54% | −2 (22/24, p = 0.88) | −24 (8/32, p < 0.001) | 11.9 / 15.0 | 48% |
| `radius` | **no box**: tokens within 12 cm of the policy's own predicted approach position (probe refit) | **76%** | +20 (26/6, p = 0.001) | −2 (5/7, p = 0.77) | 1.4 / 2.3 | 100% |
| `s1` | `baseline_lr1e5_s1` with its own box probe (refit on its tokens) | **80%** | +26 vs `baseline_lr1e5_s1` 54% (33/7, p < 0.001) | +2 (8/6, p = 0.79) | 1.5 / 2.0 | 100% |

Approach yaw error here is the executed approach yaw vs the ring, i.e. the probe's error. Without a fix, the controls' own approach is off by 7.0 / 9.1° (`baseline_lr1e5`) and 7.3 / 9.1° (`_s1`).

- **Box shifts:** a 1–2 cm shift costs nothing in closed loop. Offline val error goes from 3.4° (clean) to 3.5° (σ = 1 cm) and 5.5° (σ = 2 cm). Even at 2 cm, 96% of approaches stay within the ring's alignment tolerance.
- **No oracle box:**
  - Pooling over every token is useless: val 16.4°, closed loop 11.9° median, success equal to the control. The angle is local.
  - Pooling around the policy's own predicted approach position needs no object box and no simulator information at test time, and matches the clean-box result (76% vs 78%).
  - Offline, the predicted approach is 0.1 cm from the demo approach, a median 10 cm above the object-box centre.
  - **How the radius was chosen:** on val, from {3, 5, 8, 12} cm. At 3–8 cm no token lies in the sphere (the approach hovers above the ring), so those fall back to the 8 nearest tokens (val 3.9–4.3°). 12 cm (median 41 tokens) gave 3.2° and was used. It is the largest radius on the grid.
- **Second training seed:** the probe works the same on `baseline_lr1e5_s1` (val 3.39°, closed loop 80%, +26). It holds across training seeds.
- **What remains privileged:**
  - The probe is fit with demo grasp labels, on train only.
  - It uses the task's symmetry period (90° for the ring).
  - The fix is applied at the open keyposes before the ring is first held. That timing comes from the simulator's grasp state, although on insert peg it equals "open keyposes before the first close".

### R6b.6 Process notes

- **The copy-slope eval crashed, and training started early.** The baseline copy-slope eval crashed at 22:20 on a file-name parsing bug (names contain "+"), and the queue still marked the step done. `decopy_lr1e5` training therefore started at 23:00, before the baseline copy slope existed, contrary to the planned order. The baseline slopes were measured after that training (01:40). No number depends on the order.
- **One closed-loop job ran twice.** Both eval workers ran the `decopy_lr1e5` sort job at the same moment and appended to one file (2 rollouts per episode).
  - The cause was not found: ext4, `mkdir` not overridden, script not edited while running.
  - The two runs are interleaved and can't be separated. One record per episode was kept by a seeded coin that ignores the outcome: 41/100, against a 40% mean over all 200. The raw file is `rollouts_r6/decopy_lr1e5/place_shape_in_shape_sorter.both_runs.jsonl`.
  - The two runs disagree on 14 of 100 episodes, despite per-episode seeding. That matches round 4's run-to-run agreement.
  - **Fix:**
    - `tmux/claim.sh` does the check-and-mkdir under an exclusive `flock`; in a race test, 2 workers × 300 jobs gave each job exactly once.
    - `eval_rollouts.py` holds an exclusive lock on `<output>.lock` and exits if another process holds it.
    - A job is marked done only if its file has 100 unique episodes.
- **The probe-variant extraction ran out of memory.** At 10:12 the kernel killed it (system RAM, while 3 copy-slope evals and a smoke test ran). It was rerun unchanged.

**Reading.**
- **De-copying with this dose of perturbed data does nothing.** The policy keeps copying the yaw of the gripper it sees, even on its training samples, so closed loop is unchanged.
- **The angle the policy ignores is usable.** A linear readout of its own kf-0 tokens, used only to set the approach yaw, recovers 92% of the approach oracle's insert-peg gain. It survives 2 cm box errors, works without the oracle box when pooled around the policy's own approach prediction (76%), and works on a second training seed (80%).
- **Sort shape is not helped,** because there yaw is not the limiting factor.
- **Next step:** build the readout into the policy, e.g. a yaw head trained on the approach keypose, instead of attaching it after training.

<!-- RC:BEGIN -->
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
<!-- RCREP:BEGIN -->
**Sort replication of (f)** (`results/read_compensate/replication.md`): two same-session pairs on test 0–99. Session 4: control 38 vs (f) 53 (p = 0.003); session 5: control 45 vs (f) 49 (p = 0.503). Pooled: 83/200 vs 102/200, 31/12, McNemar p = 0.0054; scene-level sign test 22/9, p = 0.029. Cube pooled 10 vs 21 (p = 0.0034); prism 2 vs 11 (p = 0.0039).
<!-- RCREP:END -->
<!-- RC:END -->

## 1. Protocol

**Test scenes.** The main tables use 50 fixed scenes per task (`data/seeds/test`, episodes 0–49), 150 in total. Every variant runs on the same scenes, restored with `reset_to_demo`. Exception: the sort-shape cylinder's settled pose depends on the previous episode, so it differs between variants (median 1 cm, up to 6 cm) and occasionally knocks a neighbouring shape. Insert-peg scenes are identical. See DATASET.md §3, *Reproducibility check*. In round 3, six variants were evaluated on episodes 0–99 of the same seed set (100 scenes per task). Those results are in the round-3 section, and their first half is identical to the main tables.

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

**Statistics.**
- Success-rate intervals are Wilson 95% intervals.
- Variant-to-variant comparisons are **paired** (same scenes) and use the exact two-sided McNemar test on discordant episodes. *wins* = scenes only the variant solved; *losses* = scenes only the reference solved.
- With n = 50 per task, a difference has to be about 15–20 points to reach p < 0.05 on one task. The pooled 150-episode test is the more sensitive one. In the round-3 100-scene comparisons, the pooled test uses 300 paired episodes.
- No correction for multiple comparisons is applied unless stated. Rounds 1–2 report about 75 paired tests (per task and pooled). Round 3 adds 36 on 100 scenes plus 20 for the lr 1e-5 pair on 50 scenes, about 130 in total. Even if no true differences existed, about 6 nominal p < 0.05 results would be expected by chance. Read isolated per-task "significant" results with that in mind. The round-3 section applies Holm and Bonferroni corrections to its one nominally significant result.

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
| `both_lr1e5` | **0.29** | 15.2 | **0.33** | 4.0 | 0.27 | 96% | 99% |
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
- **Rotation is not improved.** Interaction-keyframe rotation error is 2.4° for the released model and 2.7–4.0° for every fine-tuned model. The lowest is `baseline_lr1e5` (2.7°), and the zoom variants are among the highest. On insert peg the zoom models are consistently worse than their matched FPS baselines at interaction keyframes: 3.4° vs 2.3° (lr 1e-4), 5.5° vs 4.0° (lr 2e-5) and 5.5° vs 2.7° (lr 1e-5) (`tables.md`, offline section). The large all-keyframe rotation errors (14–17°) come almost entirely from the first keyframe, the grasp: in the variants checked (`released`, `baseline`, `both`), its mean error is 74–114° on insert peg and sort shape, while every later keyframe averages ≤ 11°. This most likely reflects the 90° symmetry of the ring and shapes, which the quaternion metric does not account for. It should not be read as a real 15° error.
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
| `zoom_object` | 22 / 28 / 0 | 19 / 31 / 0 | 46 / 4 / 0 | 5.00 / 5.26 / 3.11 |
| `zoom_random` | 12 / 37 / 1 | 13 / 37 / 0 | 48 / 2 / 0 | 5.00 / 4.92 / 3.19 |

Almost every failure is a timeout: the arm reaches every predicted pose, but the poses are not accurate enough for the insertion or placement to register. On episodes 0–49 there are 10 planner errors out of 1950 episodes (13 variants × 150): 9 on insert peg and 1 on sort shape (`baseline_lr1e5`). On episodes 50–99 the round-3 variants add one more, for `both_lr2e5` on insert peg (3 in total over 100 scenes). Successful episodes take the same number of steps in every variant, so the methods change *whether* the task succeeds, not how quickly.

In the released checkpoint's insert-peg smoke-test failures we inspected by hand, the grasp position was right to within about 2 mm but the gripper yaw was about 50° off relative to the ring. That yaw error is the fine-geometry error the methods target. Consistent with §5, zoom improves position but not rotation, which may explain why the offline gains do not show up as successes.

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

## 10. Discussion

**What beats what.**
- *Against the matched fine-tuned baseline (lr 1e-4)*, all three methods are ahead pooled (part +5.3, zoom +3.3, both +5.3 points), mostly on insert peg (+8 to +12). This is the direction the proposal predicted, but **none of these differences is statistically significant**: the smallest pooled p is 0.215.
- *At lr 2e-5 and lr 1e-5*, the matched gap disappears or reverses. On 50 scenes it is +2.0 (p = 0.74) and −3.3 (p = 0.47); on 100 scenes it is −1.7 (p = 0.64) and −3.0 (p = 0.33). Insert peg goes the wrong way in every low-lr comparison (−13 and −17 on 100 scenes). Once the baseline is trained well, part sampling + zoom gives no closed-loop benefit at all, even with 300 paired episodes per comparison.
- *Against the released checkpoint*, nothing is better. On 100 scenes every configuration tested is within 2 points of it (pooled p ≥ 0.60). The nominal leader is `baseline_lr1e5` (+1.7). Of the two method models, `both_lr2e5` (−1.7) and `both_lr1e5` (−1.3) are ahead on sort shape (+6, +5) and behind on insert peg (−11, −9).
- *Zero-shot* application to the released weights does not help (−3.3 and −6.0 on 50 scenes, n.s.; part sampling +0.3 on 100 scenes).

**Best configuration overall:** no configuration beats the **released checkpoint** (65%, 98/150 on 50 scenes; 63%, 189/300 on 100 scenes). On 100 scenes it is statistically tied with `baseline_lr1e5` (65%), `baseline_lr2e5` (63%), `released_part` (63%), `both_lr1e5` (62%) and `both_lr2e5` (61%). Round 2 named `both_lr2e5` the best fine-tuned model (63% on 50 scenes). On 100 scenes it ranks last of these six, and the nominally best fine-tuned model is the plain FPS baseline at lr 1e-5. None of these orderings is significant. The method models are the most accurate offline at interaction keyframes (0.33 cm vs 0.58 cm for the released model), but that **does not translate into closed-loop success**.

**The fine-tuning regression.** Fine-tuning the 18-task released model on 300 demos of 3 tasks at lr 1e-4 and batch 4 costs 14 points (p = 0.001), almost all on insert peg (56% → 26%). Lowering the learning rate removes it for the FPS baseline. `baseline_lr2e5` is +10 over `baseline` (p = 0.008, 50 scenes), and on 100 scenes it ties the released checkpoint (0.0), including on insert peg (+2). `baseline_lr1e5` is +1.7 pooled and +8 on insert peg (n.s.). Round 2's estimate of a −4 residual regression on 50 scenes came mostly from episodes 0–49 favouring the released checkpoint (R3.1). The methods' lr 1e-4 "gain" was therefore most likely recovered regression rather than a real improvement: with a poorly tuned recipe, the methods may have acted partly as a regulariser. With a gentle recipe they do not help, and on insert peg they appear to hurt.

**Does the part matter?** Zoom that looks at the task-relevant area beats zoom at random locations, both offline (significant) and in closed loop (object vs random significant; part vs random not). Part-level crops do no better than whole-object crops, in closed loop or offline. The data therefore support "spend fine tokens on the relevant object". They do not support "spend them on the relevant *part*".

**Offline vs closed loop.** Zoom consistently and substantially lowers position error at interaction keyframes, roughly halving it on insert peg. That gain does not show up as more successes; at low learning rates, insert peg success actually goes *down*. Two likely reasons, neither tested directly:
- Rotation error, the dominant failure mode on insert peg, does not improve. It is higher for the zoom models than for their matched FPS baselines (insert-peg interaction keyframes: 5.5° vs 2.7° at lr 1e-5).
- The remaining position errors (about 0.3–0.6 cm) may already be below what matters for these tasks.

Round 3 rules out a third explanation offered in round 2, that the sample size was too small. With 100 scenes per task the pooled matched-pair estimates are −1.7 and −3.0, not a hidden positive effect.

**Limitations.**
- **Oracle regions.** All part, zoom and both results use ground-truth boxes from the simulator, which is privileged information a real robot does not have. The noise sweep shows that zoom's offline gain survives about 1 cm of localisation error, halves at 2 cm and reverses at 4 cm. A real part detector would need to localise parts to within about 1–2 cm.
- **n = 50 scenes per task for most variants.** Per-task differences under about 15–20 points cannot be resolved at n = 50. Six variants have 100 scenes per task (round 3), which narrows the pooled CIs to about ±5–6 points. With about 130 uncorrected tests in total, a few nominal p < 0.05 results are expected by chance. The lr 1e-4 variants, zoom controls and zero-shot zoom were not extended to 100 scenes.
- **One training seed per variant.** Seed-to-seed variance in fine-tuning is not measured, and could well be as large as the method effects reported here: the lr 1e-4 vs lr 2e-5 baselines alone differ by 10 points. The insert-peg drop for part sampling + zoom appears with two separately trained models (lr 2e-5 and lr 1e-5), which makes a single unlucky seed a less likely explanation, but it is not ruled out.
- **Short fine-tuning.** 4000 iterations at batch 4 is about 16k episode samples, far less than the released model's training. Three learning rates were tried (1e-4, 2e-5, 1e-5), and `last.pth` is always used.
- **Three tasks only.** Slide block is at ceiling for every variant and contributes little signal.
- **Offline metrics.** The validation set is small (60 episodes), and the rotation metric is not symmetry-aware (§5).

## 11. Where the numbers come from

- `results/tables.md`: success, paired tests against `baseline` and `released`, failure types, rollout token statistics, training validation and offline errors. Built by `python partzoom/make_package.py`.
- `results/tables_extra.md`: the lr 2e-5, lr 1e-5 and zoom-control paired tests, offline token retention, offline bootstrap CIs, sweeps and the benchmark. Built by `python partzoom/extra_tables.py`, run after `make_package.py`.
- `results/tables_100scenes.md`: round 3, success on 100 scenes per task (episodes 0–99) and the paired McNemar tests on them. Built by `python partzoom/ext_tables.py`.
- `results/grasp_yaw.md` / `.json`: round 4, grasp yaw, success, paired tests, cylinder sensitivity and scene drift on 100 insert-peg and sort-shape scenes. Built by `cd code && python partzoom/grasp_yaw_summary.py --root ../results/rollouts_yaw --check_dir ../logs/yaw --out ../results`. Raw episodes are in `results/rollouts_yaw/`; demo-validation results and eval logs are in `logs/yaw/`; the queue is `code/partzoom/tmux/yaw_eval.sh`.
- `figs/success_rates.png`: 50-scene success rates, built by `python partzoom/make_fig.py`.
- Raw data: `results/rollouts/<variant>/<task>.jsonl` (one line per episode) and `results/offline/<name>.json` (one row per val keyframe and seed). The main tables read only episodes 0–49 (`analyze.load_rollouts` defaults to `episodes=(0, 50)`), even for variants whose files contain episodes 0–99. The exact commands are in `code/partzoom/pipeline*.sh`, `code/partzoom/tmux/eval_worker.sh` and, for round 3, `code/partzoom/tmux/r3_train.sh`, `r3_eval.sh` and `r3_final.sh`. `logs/pipeline.log` is the timeline.
