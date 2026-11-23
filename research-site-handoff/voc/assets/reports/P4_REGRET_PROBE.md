# P4 follow-up: finite-head minimax regret (v7)

No candidate passed the training-side accuracy screen. The registered procedure retains frozen original70 greedy; no new policy is advanced. This is an exploratory analysis of previously inspected development data, with no new GPU generation and no original Q refitting.

The wrapper minimizes worst finite-head scenario regret under a predicted full-token cap. Scenarios scale original head deviations by0/.5/1/2/4/8; caps are1/.9/.8/.7 times the predicted cost of each greedy choice. A cap below the cheapest predicted action is explicitly relaxed and logged. Three fivefold cost partitions fit only a separate log-ridge100 cost predictor on256 training questions. Selection requires accuracy no lower in each partition and an average +0.1pp gain, then minimizes full tokens.

Randomized minimax regret and its mixed-strategy optimization are prior work: [Mastin, Jaillet and Chin](https://arxiv.org/abs/1401.7043). The construction here is an empirical controller wrapper, not a new minimax theorem. Bootstrap scenarios are not calibrated posterior samples.

| Radius | Predicted cost ratio | Training accuracy | Development accuracy | Development full tokens | Delta accuracy | Token saving |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 69.5312% | 75.3906% | 612.242 | +0.0000pp | 0.000% |
| 0 | 0.9 | 69.0388% | 74.7418% | 580.718 | -0.6489pp | 5.149% |
| 0 | 0.8 | 68.5464% | 74.0929% | 549.193 | -1.2977pp | 10.298% |
| 0 | 0.7 | 68.0539% | 73.4440% | 517.668 | -1.9466pp | 15.447% |
| 0.5 | 1 | 69.4949% | 74.8492% | 589.638 | -0.5415pp | 3.692% |
| 0.5 | 0.9 | 69.1166% | 74.4492% | 570.267 | -0.9415pp | 6.856% |
| 0.5 | 0.8 | 68.6865% | 73.9580% | 547.429 | -1.4326pp | 10.586% |
| 0.5 | 0.7 | 68.1554% | 73.3145% | 517.838 | -2.0762pp | 15.419% |
| 1 | 1 | 69.5090% | 74.7948% | 584.215 | -0.5958pp | 4.578% |
| 1 | 0.9 | 69.0955% | 74.2345% | 567.618 | -1.1562pp | 7.289% |
| 1 | 0.8 | 68.7223% | 73.9387% | 546.680 | -1.4519pp | 10.709% |
| 1 | 0.7 | 68.1913% | 73.3730% | 518.120 | -2.0176pp | 15.373% |
| 2 | 1 | 69.4118% | 74.5247% | 570.212 | -0.8660pp | 6.865% |
| 2 | 0.9 | 69.0508% | 74.1208% | 558.526 | -1.2698pp | 8.774% |
| 2 | 0.8 | 68.7076% | 73.8467% | 543.514 | -1.5439pp | 11.226% |
| 2 | 0.7 | 68.2867% | 73.3578% | 518.805 | -2.0328pp | 15.261% |
| 4 | 1 | 68.9425% | 74.3393% | 562.036 | -1.0513pp | 8.200% |
| 4 | 0.9 | 68.8142% | 74.0489% | 553.687 | -1.3417pp | 9.564% |
| 4 | 0.8 | 68.6733% | 73.7102% | 541.617 | -1.6805pp | 11.536% |
| 4 | 0.7 | 68.2433% | 73.2046% | 517.550 | -2.1860pp | 15.466% |
| 8 | 1 | 68.9622% | 74.2999% | 561.951 | -1.0907pp | 8.214% |
| 8 | 0.9 | 68.9098% | 73.9578% | 553.329 | -1.4328pp | 9.623% |
| 8 | 0.8 | 68.6981% | 73.5960% | 541.507 | -1.7946pp | 11.553% |
| 8 | 0.7 | 68.2072% | 73.2022% | 517.731 | -2.1884pp | 15.437% |

Audit: 20,416 probabilities and15 disjoint cost-fold models independently reloaded/recomputed; cached gold-target poisoning checks passed. The64-question baseline is75.390625% at612.2421875 full tokens. All nontrivial regret recipes lower development accuracy. The24-point grid was not used for reselection.

Local fit/search: 21.968s. A representative radius1/cap1 policy costs about 0.975ms median local CPU time for cost prediction and selection, excluding Q prediction; this is not GPU latency. Full-token prediction WAPE remains10.4316% for the same256-trained cost model.

A restrictive per-state saving cap is infeasible for177/256 training questions: greedy already has the lowest predicted action cost. This explains why requested caps do not translate into the same aggregate saving. It is not proof that an aggregate budget constraint would fail.

Next discriminating experiment remains registered budget-v6, awaiting the shared GPU. Reserved80 confirmation questions remain sealed. The full paper improvement and scaling claims remain unsupported.
