# Presentation figures

PNG at 300 dpi; one accent colour (blue `#257de0`) for Read & Compensate, greys for baselines, hatched light grey for the oracle ceiling.
Regenerate from `code/`: `python partzoom/make_presentation_figs.py` (figs 1–4, `figures_data.json`) and `python partzoom/make_presentation_renders.py` (figs 5–7; frames from `partzoom/tmux/rc_render.sh`).

| file | content | source |
|---|---|---|
| `fig1_main_results.png` | control / Read & Compensate / oracle, insert and sort; Wilson 95% CIs, exact McNemar p | `eval_logs/partzoom/read_comp/` (insert: session 1; sort: sessions 4 + 5 pooled, oracle session 1) |
| `fig2_copy_slope.png` | grasp-step prediction vs perturbed hover yaw, `baseline_lr1e5`, slope 0.99 | `results/r6_copy_slope.md` |
| `fig3_angle_readout.png` | kf-0 linear-probe yaw error (CLIP coarse 3.4°, CLIP zoom 3.6°, SAM2 2.5°) vs the policy's approach (10.4°) | `results/diag_probe_yaw.md`, `results/diag_approach_yaw.md` |
| `fig4_insert_robustness.png` | probe-guided approach on insert with true box, σ 1 / 2 cm box noise, radius (no box), all tokens; control line | `results/r6_probe_robust.md` |
| `fig5_renders_insert.png` | insert test scene 0: start, policy alone fails, Read & Compensate succeeds | re-run renders, same outcomes as the evaluation |
| `fig6_renders_sort.png` | sort test scene 13 (prism): same three panels | re-run renders, same outcomes as the evaluation |
| `fig7_insert_before_after.gif` | insert scene 0, side by side, policy alone vs Read & Compensate | as fig 5 |
