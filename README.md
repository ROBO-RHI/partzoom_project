# Part-aware token sampling and part zoom for 3D Diffuser Actor

This folder holds the experiments for the 16-831 project proposal *"Part-aware sampling and part zoom for 3D Diffuser Actor"* (Harshvardhan Aditya, Ishita Srivastava, Raghav Mehta). Everything needed to read, check or rerun the results is here.

- **Results:** [RESULTS.md](RESULTS.md). **Status: final after round 3 (2026-11-24).** Rounds 1–2: 11 variants × 3 tasks × 50 closed-loop episodes, the offline evaluations, the eval-time sweeps and the inference benchmark. Round 3: 100 test scenes per task for six variants, including a new matched pair at lr 1e-5. Headline: **nothing beats the released checkpoint.** On 100 scenes it scores 63% (189/300), and every configuration tested is within 2 points of it (all p ≥ 0.60). **Part sampling + zoom does not beat its matched baseline:** −1.7 (p = 0.64) at lr 2e-5 and −3.0 (p = 0.33) at lr 1e-5 on 100 scenes, with insert peg consistently worse (−13 and −17; the latter p = 0.009 uncorrected, not significant after multiple-comparison correction). The +3 to +5 point gains at lr 1e-4 (50 scenes, n.s.) most likely reflect a poorly tuned fine-tuning recipe.
- **How the data was made:** [DATASET.md](DATASET.md)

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

The total token budget is identical (819) for every variant. Regions are **oracle (privileged) simulator information**; see DATASET.md §5.

Each method was fine-tuned from the released checkpoint with the same recipe. FPS, part, zoom, both and the two zoom controls were trained at lr 1e-4. Matched FPS/both pairs were also trained at lr 2e-5 (`baseline_lr2e5`, `both_lr2e5`) and lr 1e-5 (`baseline_lr1e5`, `both_lr1e5`; round 3). The released weights were also run with part sampling or zoom applied zero-shot. The full list of runs is in RESULTS.md §1.

## Folder layout

```
README.md  RESULTS.md  DATASET.md
results/
  tables.md            auto-generated tables, 50 test scenes per task (make_package.py)
  tables_extra.md      lr-2e-5 / lr-1e-5 / zoom-control paired tests, offline token retention,
                       bootstrap CIs, eval-time sweeps, benchmark (extra_tables.py)
  tables_100scenes.md  round 3: 100 test scenes per task + paired McNemar tests (ext_tables.py)
                       (all numbers in RESULTS.md come from these three files, except the
                       grasp-yaw section, which comes from grasp_yaw.md)
  grasp_yaw.md/.json   grasp-yaw round: yaw at grasp vs object yaw (mod symmetry), 4 models x
                       insert + sort x 100 scenes, scene-drift check (grasp_yaw_summary.py)
  rollouts_yaw/<model>/<task>.jsonl  that round's episodes: as rollouts/ plus "grasp" events
                                     and "init_poses" (initial pose of every task shape)
  r5_disruption.md     round 5: zoom changes on the released weights, offline val (val_grasp_yaw.py)
  r5_val_grasp_yaw.md  round 5: offline val position/rotation/predicted-grasp yaw, 5 models + pairs
  r5_closed_loop.md    round 5: 100 insert + 100 sort closed loop, grasp yaw, paired tests (r5_summary.py)
  offline_r5/<name>.json, rollouts_r5/<model>/<task>.jsonl   round-5 raw files (logs in logs/r5/)
  diag_oracle_yaw.md   round 6a: oracle grasp yaw (closing step / approach) vs control, 100 insert + 100 sort (diag_summary.py)
  diag_approach_yaw.md round 6a: approach (pre-grasp) vs grasp yaw, round 4-5 logs + offline val (approach_yaw.py)
  diag_probe_yaw.md    round 6a: linear probe of object yaw from frozen CLIP coarse / CLIP zoom / SAM2 zoom (probe_yaw.py)
  offline_diag/<model>.json, rollouts_diag/<condition>/<task>.jsonl   round-6a raw files (logs in logs/diag/)
  r6_copy_slope.md     round 6b: grasp-step yaw from re-rendered wrong-yaw hovers ("copy slope"), val (decopy_eval.py)
  r6_copy_slope_train.md  the same on the de-copy models' own training hovers
  r6_offline_approach.md  round 6b: offline approach (kf 0) and grasp-step yaw, de-copy vs baselines (r6_offline.py)
  r6_closed_loop.md    round 6b: de-copy (2 seeds) and probe-guided approach, 100 insert + 100 sort (r6_summary.py)
  r6_probe_variants_<model>.md  round 6b: kf-0 probe with box / all-token / radius pooling, val (probe_variants.py)
  r6_probe_robust.md   round 6b: probe-guided approach with a shifted box, without a box, on seed 1 (r6_robust.py)
  offline_r6/, perturbed_r6/, perturbed_train_r6/, probe_var_r6/, rollouts_r6/, rollouts_r6_robust/
                       round-6b raw files (logs in logs/r6/). rollouts_r6/decopy_lr1e5/
                       place_shape_in_shape_sorter.both_runs.jsonl = the duplicated run (RESULTS.md R6b.6)
  summary.json         machine-readable success counts + validation curves
  rollouts/<variant>/<task>.jsonl   one line per test episode: success, steps, failure type,
                                    per-step predicted keyposes, token statistics, inference time
  offline/<name>.json  per-keyframe val errors for every variant and sweep; bench_infer.json
checkpoints/<variant>/last.pth (+ hparams.json)   all fine-tuned models + released checkpoint
logs/                  training logs (val metrics every 1000 it), eval logs, generation logs,
                       pipeline.log (timeline), tensorboard/
figs/regions_peg_ep0.png   oracle regions and zoom crops, checked visually
figs/success_rates.png     success per task and variant with Wilson CIs (make_fig.py)
data/seeds/            exact episode definitions for train/val/test (reproduces the test scenes)
data/packaged -> symlink to the 6.2 GB of packaged train/val demos
code/                  runnable snapshot: upstream 3DDA modules + partzoom/ (our code)
```

### Our code (`code/partzoom/`)

| file | purpose |
|---|---|
| `regions.py` | oracle part/object boxes from the simulator, and the observation hook |
| `generate_demos.py` | demo generation in 3DDA's packaged format, plus regions and seed files |
| `model.py` | `PartZoomDiffuserActor`: token selection, crops, fine-token encoding, statistics |
| `main_partzoom.py` | fine-tuning entry point (dataset with regions, random-region control) |
| `eval_rollouts.py` | closed-loop RLBench evaluation (mirrors upstream `evaluate_policy.py`) |
| `offline_eval.py` | per-keyframe position and rotation errors on val demos |
| `analyze.py`, `make_package.py` | tables, Wilson CIs, exact McNemar tests; rebuilds this folder |
| `extra_tables.py`, `make_fig.py` | extra tables (`results/tables_extra.md`) and `figs/success_rates.png`; run after `make_package.py` |
| `ext_tables.py` | round-3 100-scene table and paired tests (`results/tables_100scenes.md`) |
| `bench_infer.py` | clean inference-time and memory benchmark |
| `train_variant.sh`, `run_eval.sh`, `pipeline*.sh`, `gen_all.sh` | the exact commands that were run |
| `tmux/r3_train.sh`, `tmux/r3_eval.sh`, `tmux/r3_final.sh` | round 3: lr-1e-5 training, 100-scene evals, offline evals + tables |
| `grasp_metrics.py` | grasp-yaw metric (`eval_rollouts.py --grasp_metrics 1`): yaw of the gripper at each grasp vs the demo grasp frame, modulo object + gripper symmetry |
| `check_grasp_metric.py` | applies the metric to expert-demo grasps (should be ~0°) |
| `grasp_yaw_summary.py`, `tmux/yaw_eval.sh` | grasp-yaw round: tables (`results/grasp_yaw.md`) and the 2-worker eval queue that produced them |
| `val_grasp_yaw.py` | offline val tables: position, rotation and predicted-grasp yaw per model, paired Wilcoxon changes (`results/r5_*val*`, `r5_disruption.md`) |
| `r5_summary.py`, `tmux/r5_train.sh`, `tmux/r5_eval.sh` | round 5 (`--zoom_phase`, `--zoom_xattn`): closed-loop tables (`results/r5_closed_loop.md`), training + offline queue, 2-worker eval queue |
| `approach_yaw.py`, `diag_summary.py`, `tmux/diag_eval.sh`, `tmux/diag_offline.sh` | round 6a: approach-vs-grasp yaw (`results/diag_approach_yaw.md`), oracle tables (`results/diag_oracle_yaw.md`; `eval_rollouts.py --oracle_grasp_yaw 1/2`), closed-loop and offline queues |
| `probe_yaw.py`, `third_party/sam2/` | round 6a: linear yaw probe on frozen CLIP and SAM2 features (`results/diag_probe_yaw.md`, `figs/probe_sam2_pca.png`); vendored SAM2 encoder (Apache-2.0, see its README) |
| `perturb_hover.py`, `tmux/decopy_render.sh` | round 6b: re-renders the insert-peg pre-grasp hover rotated by δ about the gripper axis (IK, render-matched arm configuration) as extra training samples, target = demo grasp (`data/partzoom_decopy/`, not in git) |
| `main_partzoom.py --extra_dataset --extra_prob` | round 6b: appends one perturbed-hover frame to a train item with probability p (off by default; p = 0 is identical to the old loader) |
| `decopy_eval.py`, `r6_offline.py`, `r6_summary.py`, `tmux/r6_train.sh`, `tmux/r6_eval.sh`, `tmux/copy_base.sh`, `tmux/copy_train.sh` | round 6b: copy slope, offline approach table, closed-loop tables, training / eval queues |
| `probe_yaw.py export`, `probe_variants.py`, `r6_robust.py`, `tmux/pg_eval.sh`, `tmux/probe_var.sh`, `tmux/pg_robust.sh` | round 6b: probe-guided approach (`eval_rollouts.py --oracle_grasp_yaw 3 --probe_params … [--probe_pool box/all/radius --probe_box_noise σ]`), pooling variants and robustness runs |
| `tmux/claim.sh` | job claims for the eval queues (flock + mkdir; `eval_rollouts.py` also locks its `--output`) |
| `check_r5_model.py` | round-5 checks: default path bit-identical to the old code; phase rule and cross-attention token counts |
| `check_scene_repro.py`, `check_scene_repro_compare.py` | rebuild test scenes and compare every object pose (DATASET.md §3, *Reproducibility check*) |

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
