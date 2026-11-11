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
| 1. Matched accuracy | A target answer accuracy on the common question set | Minimum GPU dollars and, separately, minimum mean response time for each policy family; percentage savings and reachability |
| 2. Matched resources | A named dollar cap or mean-time cap | Maximum attainable accuracy and the percentage-point difference against the complete baseline frontier |
| 3. Joint constraints | Both dollar and mean-time caps, swept over a grid | Empirical attainable-accuracy contours, baseline advantage regions and conditional optimal paths |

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
