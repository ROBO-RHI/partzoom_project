# Group 24 final project (16-831, Fall 2026)

**Report:** *Read and Compensate: Fixing Orientation Errors in 3D Diffuser Actor*
(Harshvardhan Aditya, Raghav Mehta, Ishita Srivastava)

- **Part zoom, diagnosis, DART:** this branch. Summary in [final/RESULTS.md](final/RESULTS.md).
- **Read & Compensate (final method):** branch [`yaw-diagnostics`](https://github.com/ROBO-RHI/partzoom_project/tree/yaw-diagnostics):
  code in `code/partzoom/rc_*.py`, results in `results/read_compensate/`, figures in `results/figs_presentation/`.
  Insert peg 63% → 79% (p = 0.005); sort shape 42% → 51% over two sessions (per-scene p = 0.03).

- **All ablations and negative results:** [ABLATIONS.md](https://github.com/ROBO-RHI/partzoom_project/blob/yaw-diagnostics/ABLATIONS.md)

- **All ablations and negative results:** [ABLATIONS.md](https://github.com/ROBO-RHI/partzoom_project/blob/yaw-diagnostics/ABLATIONS.md)

The rest of this README describes the earlier experiments in more detail.

---

# Part-aware 3D Diffuser Actor, and what actually breaks it

<p align="center">
  <img src="figs/deck/gifs/mechanism_insert_onto_square_peg_ep1_fail_ok.gif" width="100%" alt="Same scene, same policy: as trained the ring jams on the spoke; with only the pre-grasp yaw aligned it succeeds">
</p>
<p align="center"><sub><b>Same held-out scene, same weights, same seed.</b> Left: the policy as trained. It holds the ring ~22° off the demo grasp, and the ring jams on top of the spoke. Right: only the policy's <i>first</i> command (the pre-grasp) is rotated to match the ring, using the simulator's object pose (<b>oracle, privileged</b>). Everything after that is the policy's own, and it succeeds in 5 steps.</sub></p>

This repo holds the experiments for the 16-831 project proposal *"Part-aware sampling and part zoom for 3D Diffuser Actor"* (Harshvardhan Aditya, Ishita Srivastava, Raghav Mehta). Everything needed to read, check or rerun the results is here.

**📽️ Deck:** [`deck/PartZoom_findings.pptx`](deck/PartZoom_findings.pptx) (19 slides, embedded videos) · **📊 Numbers:** [RESULTS.md](RESULTS.md) · **🧪 Data:** [DATASET.md](DATASET.md)

| **0 of 8** | **1.00** | **+24 pts** |
|:---:|:---:|:---:|
| configurations significantly beat the released checkpoint (63%, 300 episodes, all p ≥ 0.60) | slope: rotate the executed pre-grasp ±10°, and the grasp keeps the rotation | insert peg 57% → 81% when only the pre-grasp yaw is right (oracle, p = 7×10⁻⁵) |

**Final presentation (Group 24):** [final/Group24_PartZoom.pptx](final/Group24_PartZoom.pptx) ([PDF](final/Group24_PartZoom.pdf)), with a short results summary of the best experiments in [final/RESULTS.md](final/RESULTS.md). Rebuild: `~/deck_env/bin/python code/partzoom/viz/build_group24.py`.

## The story in one diagram

```mermaid
flowchart LR
  A["Part-aware tokens<br/>+ part zoom"]:::idea --> B["Offline error<br/>halved"]:::good
  B --> C["Closed loop: no gain<br/>0/8 beat released"]:::bad
  C --> D["Failures are jams<br/>42/44 on insert peg"]:::bad
  D --> E["Ring rotated in hand<br/>13° vs 4°"]:::bad
  E --> F["Rotation set at pre-grasp<br/>7° off, far view"]:::warn
  F --> G["Grasp copies it<br/>slope 1.00, from vision"]:::warn
  G --> H["Non-oracle fix (DART)<br/>fine-tune barely learns it"]:::bad
  classDef idea fill:#0b0f1a,stroke:#22e1ff,color:#f2f5ff,stroke-width:2px
  classDef good fill:#0b0f1a,stroke:#3dffa2,color:#f2f5ff,stroke-width:2px
  classDef bad fill:#0b0f1a,stroke:#ff3d7f,color:#f2f5ff,stroke-width:2px
  classDef warn fill:#0b0f1a,stroke:#ffb627,color:#f2f5ff,stroke-width:2px
  classDef fix fill:#3dffa2,stroke:#3dffa2,color:#0b0f1a,stroke-width:2px
```

Each box is one experiment below. Anything that uses **privileged simulator information** (oracle part boxes, true object poses) is marked as such, in amber in the deck.

## The findings, slide by slide

### 1 · The proposal: spend the token budget on the part that matters
3DDA keeps 819 visual tokens chosen by farthest point sampling. We concentrated them on the task-relevant part (**oracle part boxes**), added a zoomed high-res crop of it, and in round 4 tried a non-oracle coarse-to-fine version.

![slide: the proposal](figs/deck/slides/slide-04.jpg)

### 2 · Nothing beats the released checkpoint
![slide: nothing beats released](figs/deck/slides/slide-06.jpg)

### 3 · The paradox: twice as precise offline, worse in closed loop
![slide: paradox](figs/deck/slides/slide-07.jpg)

### 4 · Why episodes fail: the aim is fine, the ring is rotated in the hand
![slide: failure anatomy](figs/deck/slides/slide-10.jpg)

| as trained: ring rotated in hand → jammed | pre-grasp yaw aligned (**oracle**) → seated |
|:---:|:---:|
| <img src="figs/deck/jam_fail_insert_onto_square_peg_ep1_fail_ok.png" width="380"> | <img src="figs/deck/jam_ok_insert_onto_square_peg_ep1_fail_ok.png" width="380"> |

### 5 · Upper bound 1: correct the object in the hand (privileged)
![slide: in-hand compensation](figs/deck/slides/slide-12.jpg)

### 6 · Not slip: the yaw error is born at the pre-grasp
![slide: origin](figs/deck/slides/slide-13.jpg)

### 7 · The copying test: rotate the pre-grasp, and the grasp follows

```mermaid
flowchart LR
  P["Policy predicts the pre-grasp<br/>(yaw error e)"]:::idea --> R{"rotate the executed<br/>pre-grasp by δ"}:::warn
  R -->|"δ = ±10°"| G1["grasp yaw error = e − δ<br/><b>slope 1.00</b>: it copies"]:::bad
  R -->|"δ = −e (oracle)"| G2["grasp yaw error ≈ 0<br/><b>insert peg 57 → 81%</b>"]:::fix
  H["Rotate the gripper-<i>history</i> input<br/>(offline, ±5–20°)"]:::idea --> Z["prediction changes by <b>0.0°</b><br/>the encoder reads xyz only"]:::good
  classDef idea fill:#0b0f1a,stroke:#22e1ff,color:#f2f5ff,stroke-width:2px
  classDef good fill:#0b0f1a,stroke:#3dffa2,color:#f2f5ff,stroke-width:2px
  classDef bad fill:#0b0f1a,stroke:#ff3d7f,color:#f2f5ff,stroke-width:2px
  classDef warn fill:#0b0f1a,stroke:#ffb627,color:#f2f5ff,stroke-width:2px
  classDef fix fill:#3dffa2,stroke:#3dffa2,color:#0b0f1a,stroke-width:2px
```

![slide: copying test](figs/deck/slides/slide-14.jpg)

### 8 · Upper bound 2: fix one yaw, recover the whole gap (privileged)
![slide: align the pre-grasp](figs/deck/slides/slide-16.jpg)

### 9 · The attempted fix without an oracle: DART pre-grasp views (no effect)

```mermaid
flowchart LR
  D["Training demo<br/>(stored scene seed)"]:::idea --> S["Re-simulate: arm at the pre-grasp<br/>rotated by δ = ±(3° to 25°)"]:::warn
  S --> I["Render the 4 cameras<br/>(reject if the object moved)"]:::idea
  I --> X["Swap frame 1 with p = 0.5<br/>label = the demo's true grasp"]:::good
  X --> T["Fine-tune with the exact<br/>baseline_lr1e5 recipe"]:::fix
  classDef idea fill:#0b0f1a,stroke:#22e1ff,color:#f2f5ff,stroke-width:2px
  classDef good fill:#0b0f1a,stroke:#3dffa2,color:#f2f5ff,stroke-width:2px
  classDef warn fill:#0b0f1a,stroke:#ffb627,color:#f2f5ff,stroke-width:2px
  classDef fix fill:#3dffa2,stroke:#3dffa2,color:#0b0f1a,stroke-width:2px
```

![slide: DART](figs/deck/slides/slide-17.jpg)

**Result: no effect.** On the same 100 scenes per task, `dart_lr1e5` ties `baseline_lr1e5` (194/300 each, 33 wins and 33 losses) and still copies the pre-grasp yaw (copying-test slopes 0.94–1.05).

**Why:** a probe on the rotated views shows the fine-tune never fit them. Even on the exact views it was trained to correct, the predicted grasp keeps the rotation (follow 1.01, the same as the baseline). The DART frames were about 7% of the training loss at lr 1e-5, and that signal did not take hold. 

![slide: probe](figs/deck/slides/slide-18.jpg)

**Ablations: can the model learn the DART views at all? Barely.** We measured the training loss on DART views twice: with the true grasp as target, and with the copied (rotated) grasp as target. The no-DART baseline's loss is 3.6× lower with the copied target, on every view. More DART views (`dart8_p1`, ~13% of the loss) hardly change that, and cost 10 points on insert peg in closed loop (49 vs 59, p = 0.099; sort shape 44 vs 38, p = 0.26). A fit test that makes DART frames ~55% of the loss shrinks the preference for copying slowly: 0.73, 0.56 and 0.33 after 1000, 2000 and 4000 steps (baseline 1.01). At 4000 steps, the predicted grasp still keeps 82% (insert peg) and 90% (sort shape) of a ≥ 15° pre-grasp rotation on its own training views, and the yaw error on ordinary demo frames has grown from under 1° to 4–5°. Giving the rotation head 10× the learning rate makes rotation noisy (7–8° on demo frames) rather than right. Averaging diffusion samples does not fix the pre-grasp yaw either: the error is a consistent per-scene bias (two samples agree within about 1° for the released model but are both 7–11° off). Details: [RESULTS.md](RESULTS.md), DART fine-tune, D.4.

![slide: ablations](figs/deck/slides/slide-19.jpg)

### 10 · Takeaways
![slide: takeaways](figs/deck/slides/slide-20.jpg)

## What to try next

Ordered by how directly the results point to them. The first is the long training run; the others are untested proposals.

1. **Train with DART views from the start, or far longer, with the regular demos kept at full weight.** D.4 shows that the copying prior can be moved, but slowly, and that crowding out the regular demos costs rotation accuracy. Add DART frames as *extra* frames (`--dart_extra K`) instead of swapping demo frames, keep all three tasks, and train for a scratch-level budget. Track three numbers during training: the loss-check gap (`dart_losscheck.py`, should go negative), follow on |δ| ≥ 15° views (`dart_probe.py` + `probe_quick.py`, should fall toward 0), and the demo-frame yaw error (should stay near 1°). Then run closed loop and the copying test (`tmux/copy_b.sh`). Success means a copy slope well below 1 without losing rotation accuracy. The ceiling is the aligned pre-grasp: +24 points on insert peg, +11 on sort shape.
2. **A separate grasp-yaw correction head.** Raising the learning rate of the existing rotation head made all rotations noisy (`fit_rh`). A small zero-initialised residual head that predicts only a yaw correction at the grasp step, trained on DART and demo frames, could learn the correction quickly without touching the rotation the model already gets right.
3. **Recover from the jam instead of preventing it.** In 42 of 44 failed insert-peg episodes the arm stalls more than 5 mm above the release pose. A test-time rule (stall detected → lift, rotate by a few degrees, retry) needs no training and no oracle. The oracle release correction (+23 points) bounds what a perfect retry could recover.
4. **A better far-view pre-grasp yaw.** The 7° (insert peg) to 11° (sort shape) pre-grasp error is a per-scene bias, not sampling noise, so ensembling samples will not help, and part zoom and c2f did not reduce it. Options: a second look from a hover pose closer to the object before committing to the pre-grasp yaw, or a geometric refinement of the yaw from the point cloud around the predicted grasp position (no oracle regions needed).

## More mechanism videos

Each video runs the same `baseline_lr1e5` weights twice on one held-out scene: as trained (left), and with only the pre-grasp yaw aligned (right, **oracle**). These are selected fail→success scenes that illustrate the mechanism, not a summary of performance. For the rates, see slides 12 and 16. Full-size MP4s are in [`figs/visuals/mechanism/`](figs/visuals/mechanism).

| insert peg, scene 9 | insert peg, scene 81 |
|:---:|:---:|
| ![](figs/deck/gifs/mechanism_insert_onto_square_peg_ep9_fail_ok.gif) | ![](figs/deck/gifs/mechanism_insert_onto_square_peg_ep81_fail_ok.gif) |
| **sort shape (cube), scene 95** | **what the model sees at the pre-grasp: demo vs DART alternatives (wrist camera)** |
| ![](figs/deck/gifs/mechanism_place_shape_in_shape_sorter_ep95_fail_ok.gif) | <img src="figs/deck/dart_wrist_minus.png" width="32%"> <img src="figs/deck/dart_wrist_demo.png" width="32%"> <img src="figs/deck/dart_wrist_plus.png" width="32%"><br/><sub>−23° · demo · +22°, same training scene; the label for all three is the demo's true grasp</sub> |

<details>
<summary><b>Full status of every round (long)</b></summary>

**Results:** [RESULTS.md](RESULTS.md). **Status: updated 2026-12-01 (DART fine-tune); round 4 final on 2026-11-28.** Rounds 1–2: 11 variants × 3 tasks × 50 closed-loop episodes, the offline evaluations, the eval-time sweeps and the inference benchmark. Round 3: 100 test scenes per task for six variants, including a new matched pair at lr 1e-5. Round 4: symmetry-aware rotation errors, and coarse-to-fine zoom **without oracle regions** (`c2f_lr1e5`) on 100 scenes. Headline: **nothing beats the released checkpoint.** On 100 scenes it scores 63% (189/300), and every configuration tested, including c2f, is within 2 points of it (all p ≥ 0.60). **Part sampling + zoom does not beat its matched baseline:** −1.7 (p = 0.64) at lr 2e-5 and −3.0 (p = 0.33) at lr 1e-5 on 100 scenes, with insert peg consistently worse (−13 and −17; the latter p = 0.009 uncorrected, not significant after multiple-comparison correction). The +3 to +5 point gains at lr 1e-4 (50 scenes, n.s.) most likely reflect a poorly tuned fine-tuning recipe. **Round 4:** c2f ties its matched baseline exactly (194 vs 194 of 300, p = 1.00) at about 2× inference time; its fine-token gate stayed nearly closed (|tanh g| ≤ 0.02). Symmetry-aware scoring shows offline rotation errors are small (about 2° at interaction keyframes), so single-step rotation is not the bottleneck. **Failure analysis (no training):** in failed episodes the policy aims as precisely as in successful ones; failures come from the object sitting rotated or offset in the gripper (the ring jams on the spoke, shapes jam on the sorter), which the cloned policy never learned to compensate for or recover from. (RESULTS.md, Failure analysis). **In-hand compensation (no training):** with oracle (privileged) compensation of the in-hand pose at release, success rises from 57% to 80% on insert peg (p = 3×10⁻⁵) and from 41% to 54% on sort shape (p = 0.007). The in-hand rotation is not slip. It is the yaw predicted at the pre-grasp step from the initial view (about 7° off on insert peg), which the grasp step keeps instead of re-estimating near the object (RESULTS.md, In-hand compensation). **Copying test:** rotating the executed pre-grasp by ±10° carries into the grasp (slope ≈ 1). The model reads this visually: it never reads its own history rotation. With the pre-grasp aligned to the object (privileged), insert peg reaches 81% (+24, p = 7×10⁻⁵) and sort shape 52% (+11, p = 0.052) (RESULTS.md, Copying test). **DART fine-tune (non-oracle, 2026-12-01):** training on rendered rotated pre-grasp views had no effect (194 vs 194 of 300). A probe shows the model never fit those views (RESULTS.md, DART fine-tune). **DART ablations:** more DART views, a ~55% DART share for up to 4000 steps and a 10× faster rotation head shrink the model's preference for copying only slowly, and at the cost of rotation accuracy; the pre-grasp yaw error is a per-scene bias, so averaging samples does not help (RESULTS.md, D.4; continuation to 8000 steps running at the time of writing).

</details>

## What was tested

The base model is **3D Diffuser Actor (3DDA)** with its released 18-task PerAct checkpoint. The diffusion head, the losses and the cross-attention of trajectory queries to all 4096 scene tokens are unchanged. The only thing that changes is **which 819 visual tokens** (N/5, the fixed budget) the trajectory tokens see in the relative self-attention layers. Upstream picks them by farthest-point sampling (FPS) in feature space.

| variant | tokens in the 819 budget |
|---|---|
| FPS (upstream) | 819 coarse tokens by FPS |
| **part-aware sampling** | coarse tokens inside the oracle part regions first (capped at 50% of the budget, FPS within the region), the rest by FPS over the scene |
| **part zoom** | 563 coarse tokens by FPS + 256 **fine** tokens. Fine tokens come from re-encoding 128 × 128 RGB + point-cloud crops around each part in every camera (2 regions × 4 cameras), are lifted into the same 3D frame, and in-region fine tokens are kept first |
| **both** | part-aware coarse selection (563) + 256 fine zoom tokens |
| whole-object zoom | zoom around the whole object (e.g. the full peg base) instead of the part |
| random-region zoom | zoom crops with the same box sizes at random workspace locations |
| **coarse-to-fine zoom (`c2f`, round 4, no oracle)** | 819 coarse tokens by FPS (upstream), plus 2048 fine tokens from 128-px crops around the current gripper and around a target point (training: ground-truth next keypose + 2 cm noise, or the gripper 25% of the time; inference: the model's own first-pass prediction, so 2 passes). The fine tokens are read by a separate copy of the pretrained cross-attention, blended in through a zero-initialised gate, so at initialisation the model is exactly the released one. `c2f_lr1e5_1pass` = same checkpoint, first pass only |

The budget of 819 tokens for the self-attention is identical for every variant; c2f's fine tokens enter only through its extra gated cross-attention. Regions for part / zoom / both and the zoom controls are **oracle (privileged) simulator information**; see DATASET.md §5. c2f uses no regions.

Each method was fine-tuned from the released checkpoint with the same recipe. FPS, part, zoom, both and the two zoom controls were trained at lr 1e-4. Matched FPS/both pairs were also trained at lr 2e-5 (`baseline_lr2e5`, `both_lr2e5`) and lr 1e-5 (`baseline_lr1e5`, `both_lr1e5`; round 3). `c2f_lr1e5` (round 4) uses the `baseline_lr1e5` recipe, with its new parameters at lr 1e-4. The released weights were also run with part sampling or zoom applied zero-shot. The full list of runs is in RESULTS.md §1.

## Visuals

All images and videos are in [`figs/visuals/`](figs/visuals). Full-resolution MP4s for slides are in [`figs/visuals/videos/`](figs/visuals/videos). Part regions in every visual are **oracle (privileged) simulator information**.

### Where the token budget goes

Each method keeps 819 visual tokens for the trajectory's self-attention. Upstream FPS spreads them across the whole scene. Part-aware sampling and part zoom concentrate them on the manipulated part and the receiving part, which is where the end effector interacts.

![token selection, insert peg](figs/visuals/tokens_insert_onto_square_peg.png)

*Held-out insert-peg demo. Columns: scene with oracle part regions (cyan), then the tokens kept by upstream FPS, part-aware sampling, and part-aware + zoom (dots; heat = token density; light-cyan dots = fine zoom tokens), then the two 128-px zoom crops per camera. Same figure for the other tasks: [sort shape](figs/visuals/tokens_place_shape_in_shape_sorter.png), [slide block](figs/visuals/tokens_slide_block_to_color_target.png).*

| upstream FPS vs ours, over one demo (front and wrist cameras) | |
|---|---|
| ![](figs/visuals/token_focus_insert_onto_square_peg.gif) | ![](figs/visuals/token_focus_place_shape_in_shape_sorter.gif) |

### How close the tokens are to the end effector

![token distance](figs/visuals/token_distance.png)

Measured over 260 held-out keyframes from the 3 tasks:

| tokens | median distance to end effector | within 5 cm | within 10 cm | inside oracle parts |
|---|---|---|---|---|
| all 4096 scene tokens (reference) | 54.0 cm | 4.8% | 10.6% | 5.1% |
| upstream FPS (819) | 29.9 cm | 10.3% | 17.5% | 10.8% |
| part-aware sampling (819) | 27.2 cm | 15.9% | 26.0% | 23.2% |
| **part-aware + part zoom (819)** | **22.3 cm** | **20.3%** | **31.4%** | **50.8%** |

Raw numbers are in [`figs/visuals/token_distance.json`](figs/visuals/token_distance.json).

### Closed-loop rollouts: matched baseline vs ours on the same test scene

Each video runs `baseline_lr1e5` (upstream FPS) and `both_lr1e5` (part-aware + zoom) on the same held-out scene, with the same seed. The insets show the tokens each policy used at its latest decision (white ring = predicted next keypose). The policy sees only its usual four 256-px cameras; the large view comes from an extra camera added only for the video.

| ours succeeds, baseline fails (insert peg, scene 8) |
|---|
| ![](figs/visuals/rollout_insert_onto_square_peg_ep8_fail_ok.gif) |
| **ours succeeds, baseline fails (sort shape, scene 27)** |
| ![](figs/visuals/rollout_place_shape_in_shape_sorter_ep27_fail_ok.gif) |
| **baseline succeeds, ours fails (insert peg, scene 4)** |
| ![](figs/visuals/rollout_insert_onto_square_peg_ep4_ok_fail.gif) |

These clips are **selected examples, not a summary of performance**. Over 100 scenes per task the two models are statistically tied (RESULTS.md, Round 3), and insert peg is where ours does worse. [`figs/visuals/videos/`](figs/visuals/videos) has 18 rollouts across all three tasks, covering wins, losses and ties for both models. Each video is a fresh re-run; on borderline scenes the outcome can differ from the logged evaluation, because of GPU-level numerical noise. File names end in `<baseline>_<ours>` outcome (`ok`/`fail`) for that run.

## Folder layout

```
README.md  RESULTS.md  DATASET.md
deck/PartZoom_findings.pptx   summary deck, 19 slides with embedded videos (build_deck.py)
results/
  tables.md            auto-generated tables, 50 test scenes per task (make_package.py)
  tables_extra.md      lr-2e-5 / lr-1e-5 / zoom-control paired tests, offline token retention,
                       bootstrap CIs, eval-time sweeps, benchmark (extra_tables.py)
  tables_100scenes.md  rounds 3-4: 100 test scenes per task + paired McNemar tests (ext_tables.py)
  rotation_symmetry.md round 4: raw vs symmetry-aware rotation errors (sym_rot.py)
                       (the tables in RESULTS.md come from these files)
  summary.json         machine-readable success counts + validation curves
  rollouts/<variant>/<task>.jsonl   one line per test episode: success, steps, failure type,
                                    per-step predicted keyposes, token statistics, inference time
  offline/<name>.json  per-keyframe val errors for every variant and sweep; bench_infer.json
  offline_sym/<name>.json  round 4: offline re-runs with raw predicted/demo poses (input to sym_rot.py)
  failure_analysis.md  failure patterns (8 models x 100 scenes) + release-replay tables (fail_patterns.py,
                       diag_spokes_summary.py, diag_sorter_summary.py)
  diag/release_*.jsonl  per-episode simulator state at the policy's release (diag_inhand.py, baseline_lr1e5)
  compensation.md      oracle in-hand compensation + grasp-yaw tables (comp_summary.py, trace_summary.py,
                       offline_kf_yaw.py)
  copy_test.md         copying test tables (copy_summary.py)
  copy/                offline history-yaw perturbation (copy_test_offline.py) and closed-loop pre-grasp
                       rotation runs (comp_eval.py --pre_delta; align = PRIVILEGED)
  comp/                per-episode none/release/carry runs (comp_eval.py; release, carry = PRIVILEGED),
                       grasp traces (grasp_trace.py), expert in-hand references (demo_inhand_ref.py)
checkpoints/released/diffuser_actor_peract.pth   released 3DDA PerAct checkpoint (git LFS, 161 MB)
checkpoints/<variant>/weights_delta.pth          every fine-tuned model as a compact delta (git LFS, ~12 MB)
checkpoints/<variant>/hparams.json               full training configuration and command line
logs/                  training logs (val metrics every 1000 it), eval logs, generation logs,
                       pipeline.log (timeline), tensorboard/
figs/regions_peg_ep0.png   oracle regions and zoom crops, checked visually
figs/success_rates.png     success per task and variant with Wilson CIs (make_fig.py)
figs/visuals/              token-selection figures, token-distance plot, GIFs; videos/ = MP4 rollouts for slides;
                           mechanism/ = as-trained vs pre-grasp-aligned (oracle) videos (mechanism_video.py)
figs/deck/                 deck assets (deck_assets.py), slides/ = slide images used in this README,
                           gifs/ = compact mechanism GIFs (export_figs.sh)
data/seeds/            exact episode definitions for train/val/test (reproduces the test scenes)
data/packaged -> symlink to the 6.2 GB of packaged train/val demos
code/                  runnable snapshot: upstream 3DDA modules + partzoom/ (our code)
```

### Our code (`code/partzoom/`)

| file | purpose |
|---|---|
| `regions.py` | oracle part/object boxes from the simulator, and the observation hook |
| `generate_demos.py` | demo generation in 3DDA's packaged format, plus regions and seed files |
| `model.py` | `PartZoomDiffuserActor`: token selection, crops, fine-token encoding, coarse-to-fine gated zoom (`c2f=True`, round 4), statistics |
| `main_partzoom.py` | fine-tuning entry point (dataset with regions, random-region control) |
| `eval_rollouts.py` | closed-loop RLBench evaluation (mirrors upstream `evaluate_policy.py`) |
| `offline_eval.py` | per-keyframe position and rotation errors on val demos |
| `analyze.py`, `make_package.py` | tables, Wilson CIs, exact McNemar tests; rebuilds this folder |
| `extra_tables.py`, `make_fig.py` | extra tables (`results/tables_extra.md`) and `figs/success_rates.png`; run after `make_package.py` |
| `ext_tables.py` | 100-scene table and paired tests (`results/tables_100scenes.md`) |
| `sym_rot.py` | round 4: symmetry-aware rotation errors (`results/rotation_symmetry.md`) |
| `bench_infer.py` | clean inference-time and memory benchmark |
| `train_variant.sh`, `run_eval.sh`, `pipeline*.sh`, `gen_all.sh` | the exact commands that were run |
| `tmux/r3_train.sh`, `tmux/r3_eval.sh`, `tmux/r3_final.sh` | round 3: lr-1e-5 training, 100-scene evals, offline evals + tables |
| `tmux/r4_sym.sh`, `tmux/r4_train.sh`, `tmux/r4_eval.sh`, `tmux/r4_final.sh` | round 4: symmetry offline re-runs, c2f training (`--c2f 1 --new_param_lr 1e-4`), 100-scene evals (`--c2f_passes 2` / `1`), tables |
| `comp_eval.py`, `grasp_trace.py`, `copy_test_offline.py` + `*_summary.py` | failure analysis, in-hand compensation, copying test (see RESULTS.md) |
| `dart_gen.py`, `dart_selftest.py`, `dart_probe.py`, `dart_summary.py`, `tmux/dart.sh`, `tmux/dart2.sh`, `tmux/dart_more.sh`, `tmux/abl.sh` | DART pre-grasp alternatives, loader self-test, `dart_lr1e5` training and evaluation (`main_partzoom.py --dart_dir --dart_p`) |
| `dart_losscheck.py`, `probe_quick.py`, `dart_extra_test.py`, `kf0_seed_spread.py`, `tmux/fit.sh`, `tmux/fit_long.sh`, `tmux/fit_long2.sh`, `tmux/finish_abl.sh` | DART ablations (D.4): loss on DART views with the true vs the copied target, quick probes, extra DART frames per sample (`main_partzoom.py --dart_extra`, `--fast_keys`) and its self-test, seed spread of the pre-grasp yaw |
| `viz/mechanism_video.py`, `viz/deck_assets.py`, `viz/build_deck.py`, `viz/export_figs.sh` | mechanism videos, deck assets, the deck itself, README figures (deck built with python-pptx) |

## Rerunning

```bash
cd code && source partzoom/env.sh       # conda env 3d_diffuser_actor, CoppeliaSim 4.1, xvfb
# fine-tune one variant (4000 it, batch 4, ~2.2 h on a T4):
bash partzoom/train_variant.sh zoom 4000 --zoom 1
# closed-loop eval on the 50 fixed test scenes:
bash partzoom/run_eval.sh zoom train_logs/partzoom/zoom/last.pth insert_onto_square_peg 0:50 --max_steps 12 --zoom 1
# tables:
python partzoom/make_package.py --no_ckpt --out ..
python partzoom/extra_tables.py --out .. && python partzoom/ext_tables.py --out .. && python partzoom/make_fig.py --out ..
```

The flags for every variant, at training and evaluation, are listed in `code/partzoom/pipeline.sh`, `pipeline2.sh` and `tmux/eval_worker.sh`; the offline evaluations, sweeps and benchmark are in `pipeline3.sh`. Each training run's full command line is saved in `checkpoints/<variant>/hparams.json` under `reproducibility.command_line`.

Environment: AWS instance, one NVIDIA T4 (16 GB), 4 vCPUs, 15 GB RAM. Software: conda env `3d_diffuser_actor` (PyTorch with CUDA, DGL 1.1.2 cu116, CLIP), CoppeliaSim 4.1, and the PyRep and RLBench PerAct forks installed in `~/PyRep` and `~/RLBench`.

## Checkpoints (Git LFS)

The checkpoints are stored with [Git LFS](https://git-lfs.com). After cloning, run `git lfs install && git lfs pull`, or install git-lfs before cloning.

- `checkpoints/released/diffuser_actor_peract.pth` is the released 3D Diffuser Actor PerAct checkpoint, unchanged. Every fine-tuned model starts from it.
- `checkpoints/<variant>/weights_delta.pth` holds **only the tensors that changed during fine-tuning** (about 11 MB of the 160 MB of weights; the frozen CLIP conv weights are identical) plus the SHA-256 of the released checkpoint. On load it is overlaid on the released checkpoint, which rebuilds the exact full weights. Every delta was checked to rebuild a state dict bit-for-bit identical to the original `last.pth`. Optimizer state is not included, so it is enough for evaluation and further fine-tuning but not for resuming the exact training run.
- `code/partzoom/model.py: load_released_weights()` accepts either format, so all scripts take a delta path directly. For example: `run_eval.sh both_lr1e5 ../checkpoints/both_lr1e5/weights_delta.pth insert_onto_square_peg 0:100 --max_steps 12 --token_mode part --zoom 1`. To write out a full checkpoint instead:
  ```python
  from partzoom.delta_ckpt import load_full_state_dict
  import torch; torch.save({"weight": load_full_state_dict("checkpoints/zoom/weights_delta.pth")}, "zoom_full.pth")
  ```
