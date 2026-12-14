# How the three VoC experiments relate to Chinchilla

The reference is Hoffmann et al.,
[Training Compute-Optimal Large Language Models, Section3](https://arxiv.org/html/2203.15556v1#S3).
Its three estimation approaches are: vary training tokens within fixed model
sizes; compare model sizes along fixed-FLOP profiles; and fit a joint empirical
loss surface over parameter count and training tokens. The curved profiles and
efficient frontier follow measured training runs and their fitted response.

Our three requested experiments borrow the **controlled comparison and
frontier** idea. They are not a replication of those three approaches: our solver
size is fixed, and the varying quantities are inference policies, measured GPU
allocation and response time. Chinchilla's training FLOPs should not be renamed
as our inference dollars, nor should its curve shape be imposed on our data.

| VoC experiment | Quantity held fixed | Main reported effect |
| --- | --- | --- |
| 1. Matched accuracy | A target answer accuracy on the common question set | Minimum full generated tokens, GPU dollars and mean response time separately; percentage savings and reachability |
| 2. Matched resources | A named token, dollar or mean-time cap | Maximum attainable accuracy and the percentage-point difference against the complete baseline frontier |
| 3. Joint constraints and relation | Token/time or dollar/time caps; fixed-backbone budget sweeps | Joint attainable accuracy, token–accuracy observations, measured-cost contours and predictive checks of fitted relationships |

Every actual setting must remain visible. Expected mixtures of settings are
calculated frontier estimates rather than newly observed controllers. Statistical
uncertainty is based on shared question blocks; interpolating a denser grid adds
no independent evidence. Fixed-accuracy money/time minima can be achieved by
different mixtures and must not be credited to one jointly optimal policy.

There is presently no validated two-variable parametric law for VoC accuracy.
The small StageA pilot therefore uses measured-policy envelopes, not an assumed
power law, preference penalty or forced U-shaped contour. A future response-surface
claim would need enough independent settings, held-out predictive validation,
uncertainty and a clearly defined resource model. GPU inference charges and
controller-training/session expenses must remain separate in all views.

This mapping is methodological context, not new result evidence. The requested
three resource views are frozen in[the StageA protocol](BATCH_TAIL_STAGE_A_PROTOCOL.md).

2026-11-13 supplement: Dense Stop measures35 configurations, including nine
fixed reasoning allowances, on64 fresh official-test questions. The subsequent
frozen confirmation retains the same nine fixed configurations and15 controls
in its complete19-setting design. Before opening the confirmation outcomes,
the old fixed-budget logistic-quadratic curve is frozen for a cross-cohort
prediction challenge. Its RMSE/MAE are compared with an old-cohort constant on
the identical in-support settings. All out-of-support observations remain,
with no extrapolated prediction. This plan was fixed after generation began,
before target unblinding; it does not change the controller or primary test.
[Plan and frozen coefficients](../artifacts/dense-curve-transfer-20261113/REGISTRATION.json).
This remains a single-backbone prediction check, not Chinchilla's parameter/token
scaling law or nine independent experiments.
