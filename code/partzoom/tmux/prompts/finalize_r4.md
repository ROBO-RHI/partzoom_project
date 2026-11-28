You are running unattended (cron, headless) on the user's AWS GPU machine. The user is away and has asked you to write up round 4 of their experiments. Nobody will answer questions. Report results honestly.

Context: read ~/.claude/projects/-home-ubuntu/memory/partzoom-project.md first. The deliverable is the git repo ~/harsh/partzoom_project; the user pushes it themselves. Run `source ~/3d_diffuser_actor/partzoom/env.sh` before any Python. The timeline is ~/3d_diffuser_actor/logs_partzoom/pipeline.log, which ends with R4_PACKAGE_DONE.

Round 4 tested ideas proposed after round 3, which found that part sampling and part zoom with oracle regions tie with 3D Diffuser Actor:
1. **Symmetry-aware rotation errors.** results/rotation_symmetry.md, made by partzoom/sym_rot.py, re-scores rotation on held-out demos, taking into account the 4-fold symmetry of the square ring and the shape symmetries in sort shape, plus the gripper's 180° symmetry. It answers whether rotation is really the bottleneck.
2. **Coarse-to-fine zoom without oracle regions** (`c2f_lr1e5`):
   - 128-px crops around the current gripper and around a target point. In training the target is the ground-truth next keypose plus 2 cm noise (25% of the time the gripper instead). At inference it is the model's own first-pass prediction, giving 2 passes.
   - The 2048 fine tokens go through a separate *gated* cross-attention: a copy of the pretrained one, blended in through a zero-initialised gate. At initialisation the model is exactly the released one; this was verified.
   - Trained like `baseline_lr1e5` (lr 1e-5, 4000 iterations, batch 4), with the new parameters at lr 1e-4.
   - `c2f_lr1e5_1pass` is the same checkpoint with only the first pass (gripper-centred crops).
   - Both were evaluated on 100 test scenes per task. The matched baseline is `baseline_lr1e5` (100 scenes, already done); also compare with `released` and `both_lr1e5`.

Tasks:
1. Check completeness: c2f_lr1e5 and c2f_lr1e5_1pass each have 3 tasks × 100 unique episodes (eval_logs/partzoom/<name>/<task>.jsonl), and the offline jsons exist. Rerun only missing pieces, with the same commands as partzoom/tmux/r4_*.sh.
2. Add a section **"Round 4: symmetry-aware rotation and coarse-to-fine zoom (no oracle)"** to ~/harsh/partzoom_project/RESULTS.md. Include:
   - the rotation-symmetry table and what it implies;
   - the 100-scene success table and paired McNemar tests (results/tables_100scenes.md);
   - offline position and rotation errors;
   - inference cost (2 passes means about 2× time per step);
   - a plain conclusion.
   Update the key findings at the top. Take every number from the tables or raw files; never invent one. Keep the oracle and non-oracle distinction explicit: c2f uses **no** oracle information.
3. Add the new variant to the README variant list and update the status line.
4. `git add -A && git commit` in ~/harsh/partzoom_project, with a message ending with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. **Do not push.** Make sure no file over 50 MB is staged.
5. Add one or two lines on the round-4 outcome to the memory file, and append a dated summary to ~/3d_diffuser_actor/logs_partzoom/autopilot.log.

Do not publish anything externally, do not delete results, and do not start new experiments beyond rerunning missing pieces.
