# Sort replication of (f): two same-session pairs

Sort shape, test scenes 0–99, `baseline_lr1e5`, `--grasp_metrics`. Each session runs the control (policy alone) and (f) (star and moon uncorrected; cube: refit approach probe; prism: refit approach probe + in-hand compensation; contact search for cube and prism) side by side with identical arguments; session 4 is the original (f) run, session 5 the replication. p: exact McNemar, (f) vs the same-session control, paired over scenes (*only/only* = scenes only that arm solved). *Pooled* pairs the 200 (session, scene) runs; *scene-level* is an exact sign test over scenes on the two-session total, which does not treat a scene's two runs as independent.

| shape | n | s4 control | s4 (f) | s4: only/only, p | s5 control | s5 (f) | s5: only/only, p | pooled control | pooled (f) | pooled: only/only, p | scene-level: better/worse, p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cube | 21 | 4 | 12 | 8/0, p = 0.008 | 6 | 9 | 4/1, p = 0.375 | 10/42 | 21/42 | 12/1, p = 0.00342 | 9/1, p = 0.0215 |
| cylinder | 17 | 9 | 13 | 4/0, p = 0.125 | 11 | 11 | 1/1, p = 1.000 | 20/34 | 24/34 | 5/1, p = 0.219 | 4/1, p = 0.375 |
| prism | 23 | 1 | 5 | 4/0, p = 0.125 | 1 | 6 | 5/0, p = 0.062 | 2/46 | 11/46 | 9/0, p = 0.00391 | 6/0, p = 0.0312 |
| star | 19 | 6 | 8 | 3/1, p = 0.625 | 11 | 6 | 1/6, p = 0.125 | 17/38 | 14/38 | 4/7, p = 0.549 | 3/5, p = 0.727 |
| moon | 20 | 18 | 15 | 0/3, p = 0.250 | 16 | 17 | 1/0, p = 1.000 | 34/40 | 32/40 | 1/3, p = 0.625 | 0/2, p = 0.5 |
| **all** | 100 | 38 | 53 | 19/4, p = 0.003 | 45 | 49 | 12/8, p = 0.503 | 83/200 | 102/200 | 31/12, p = 0.0054 | 22/9, p = 0.0294 |

**Run-to-run noise on identical scenes** (same arm, session 4 vs session 5): 
- control: same outcome on 87/100 scenes; s4-only 3, s5-only 10 (p = 0.09).
- (f): same outcome on 82/100 scenes; s4-only 11, s5-only 7 (p = 0.48).
