# Cost-aware action choice with RESTART retained

The four original actions and Qwen3-0.6B runtime remain available at the
4,608-token budget. A new output-cost model is paired with ridge estimates
of each action's correctness uplift over STOP. The chosen quality model
reuses original70's trained action gaps and ensemble spread as input
features. Its training questions are disjoint from the original checkpoint's
training and calibration questions. The v3 and v6 archives provide 352
prefixes for 256 unique training questions. Shared question IDs stay in
the same fold. Each question has equal weight in aggregate selection.

The predeclared menu contains 128 combinations of features, token prices,
RESTART surcharges and estimation margins. The lowest-cost region retains
some RESTART decisions. No single recipe clears the two-panel accuracy and
10% output gate. The frozen diagnostic uses the original70 features,
token price 0.35, and zero additional RESTART surcharge. Its out-of-fold
accuracy changes by -1.37 points and it saves 12.25% of full outputs.

| 48 archived v49 questions | Observed accuracy | Full output tokens per question |
| --- | ---: | ---: |
| Original70 greedy | 75.00% | 575.47 |
| Fixed STOP | 74.31% | 473.84 |
| Fixed VERIFY with STOP fallback | 77.78% | 603.36 |
| Frozen RESTART-retained rule | 76.39% | 548.86 |
| Training-constrained recipe mixture, expected | 77.08% | 632.04 |

The retained rule chooses STOP on 123 of 144 states, VERIFY on 10,
CONTINUE on seven, and RESTART on four. Against original70 greedy, the
accuracy change is +1.39 points with a paired question 95% interval of
[-2.08, +4.86]. Full-output saving is 4.62% [-3.83%, +11.88%].
Selected-action WAPE on realized costs is 17.77%. On the 64-question v3
development panel, the rule saves 16.67% of tokens with -2.34 accuracy
points. On the 32-question v6 panel, it saves 2.58% with +1.56 points.
The v3 and v6 development panels share questions and use different prefixes.

For archived prefix seeds 71001, 71003, and 71009, the paired accuracy
changes are +4.17, 0.00, and 0.00 points, respectively. Their token savings
are 13.57%, 4.26%, and -3.62%. RESTART is selected one, one, and two times,
respectively. The aggregate saving does not recur on all three seeds.

A follow-up linear program mixes recipes that select RESTART on training.
It enforces mean accuracy gain of 0.1 points and nonnegative accuracy
change on both training panels. The training minimum is 578.36 output
tokens per question, versus original70 greedy at 576.85. This is a
constraint check over the tested recipe menu. The weights are frozen using
the training ledger, then scored in expectation on the archived panel.

MetaCtrl's author repository currently lists a README and provides no
controller checkpoint. SURE-Act's published controller predicts outcomes
for its ToolSandbox action set. Qwen's public Math PRM is available as a
separate source of prefix quality scores. These components have different
input or action interfaces from this executor. This run reuses the local
frozen original70 values and fits the additional heads on CPU.
[MetaCtrl repository](https://github.com/binbin2xs/MetaCtrl).
[SURE-Act](https://arxiv.org/html/2610.24194v1#S3.SS3).
[Qwen Math PRM](https://huggingface.co/Qwen/Qwen2.5-Math-PRM-7B).

The 48-question outcomes are archived replay. The incumbent remains in use,
and the 80 reserved confirmatory questions stay sealed. The fitted weights,
full menu, audit hashes and replay metrics are in
`artifacts/stochastic-restart-retained-v1`.
