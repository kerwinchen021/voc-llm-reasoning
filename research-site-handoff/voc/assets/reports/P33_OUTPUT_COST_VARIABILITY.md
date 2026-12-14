# Variability in the token bill for the same query

For the 358 MathQA questions that use the generative path in v68, the two
observed token totals differ by an average of 226.56 tokens. A point estimate
that sees only the query must be the same for its two draws. For observed
totals \(y_1,y_2\), the triangle inequality gives
\(|y_1-\hat y|+|y_2-\hat y|\geq |y_1-y_2|\). The resulting WAPE floor is
15.12% [13.76%, 16.51%] on this paired sample. The actual query-stage
forecast has 32.14% WAPE.

The original Q action agrees across both draws on 260 questions. For a
query-and-action-only predictor, these matching pairs contribute a 6.61%
lower bound to WAPE measured across all 358 fallback questions. Predictors
that can read the actual native prefix can use additional information. The
measured post-Q forecast has 23.55% WAPE and a mean forecast of 747.86
generated tokens versus 749.17 observed.

The floor describes two observed draws per question. The next experiment
reports the point-estimate error and the empirical coverage of two budget
reservations calibrated on older questions.

- [Paired cost-variability audit](../outputs/stochastic-mathqa-official-validation-replication-v1-metal/COST_VARIABILITY_AUDIT.json)
- [Independent validation results](P26_MATHQA_VALIDATION_REPLICATION.md)
