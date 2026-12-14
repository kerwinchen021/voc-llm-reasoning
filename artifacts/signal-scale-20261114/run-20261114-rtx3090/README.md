# Audited repeated-signal development screen

Completed 512 training questions × four repeats and 128 new validation questions × two repeats, with three actions per question/repeat: **6,912 nonaliased actions**. Solver: pinned Qwen3-0.6B FP16 on RTX 3090. Model selection used training-only nested folds; validation decisions were sealed before outcomes. All source, raw-output, model and decision checks passed. Nine final-answer cap hits occurred in training and zero in validation; all were retained.

The registered expansion gate **failed**. The final selected full-hidden ridge uses alpha 100. Its nested-CV gain MSE is 0.0563782 versus constant 0.0562502 (0.228% worse), with utility difference −0.001604. Validation gain MSE improves only 0.123% relative to constant, below the fixed 5% condition.

| Validation policy | Accuracy | Full generated tokens | Utility at 0.15/1024 |
|---|---:|---:|---:|
| Selected full-hidden ridge | 72.6563% | 360.6211 | 0.673737 |
| Train-fitted constant | 72.6563% | 360.6211 | 0.673737 |
| Fixed384 | 75.7813% | 576.8984 | 0.673306 |

Selected and constant both choose STOP for all 128 validation questions, so their observed paired differences and intervals are exactly zero. This is identical behavior, not proof of equal population-optimal policies. Against Fixed384, selected accuracy differs by −3.125 percentage points (95% question-bootstrap interval [−8.984, 2.734]); it saves 216.277 tokens ([161.289, 269.768]), while utility difference 0.000431 has interval [−0.060985, 0.060822]. The observed accuracy loss exceeds the registered one-point allowance. No quality-preservation or learned-policy advantage is established.

The data collection took 4,181.86 seconds, including loading, training and all counterfactual branches. This is not deployed-policy latency. Raw archive: 5,403,376 bytes, SHA256 `7983aee5def2d623a9393197127416254ebd8f1aaee608fad09f23d4c51c13b8`. Execution source `ce9a60b82b25a8d4a2725d6d4772e420714e4244`, 401 files verified. The instance was inactivated after the full archive was backed up and verified; its disk was preserved.

`RESULTS.json` retains every gate check, per-question values, paired intervals and source hashes. This is a fresh development screen, not a confirmatory study or a reason to expand automatically.
