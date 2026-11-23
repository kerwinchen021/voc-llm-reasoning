# Accuracy precision in the larger paired tests

The completed 512-question replication contains 1,024 paired outcomes. The
candidate corrects 87 Original70 misses and loses 64 Original70 correct
answers. The two policies agree on correctness in the other 873 pairs. The
per-question gains from the two inference seeds have correlation 0.42.

Using variance across questions, averaging the two draws within each question,
gives the following planning estimates for another cohort with similar paired
discordance. The registered eight-question block bootstrap remains the primary
analysis for the already running hardware experiment.

| Independent questions with two draws each | Approximate 95% accuracy half-width |
| ---: | ---: |
| 512 | 2.80 percentage points |
| 816 | 2.22 percentage points |
| 896 | 2.12 percentage points |
| 1,500 | 1.64 percentage points |
| 3,000 | 1.16 percentage points |

The +0.10-point target is a per-seed point estimate. Under this variance, a
true gain of +2 points takes about 2,055 independent questions at two draws
each for an 80% chance that the lower two-sided 95% confidence limit exceeds
zero. For a +1-point gain the estimate rises to 8,217. For a +0.10-point gain
it exceeds 800,000. These normal-approximation projections concern one planned
comparison. Evidence of a positive gain and adequate precision to quantify a
gain of 0.10 points are distinct reporting outcomes.

At the same 1,024 paid policy pairs, the estimated half-width is 2.35 points
for 1,024 questions with one draw, 2.80 for 512 questions with two draws and
3.54 for 256 questions with four draws. These estimates assume each new draw
has similar conditional variance. Overall accuracy benefits from question
breadth, while repeated draws enable a direct stability check across seeds.
The large paired studies retain the two-seed design and prioritize new question
groups for additional compute.

The audit recomputes both accuracy totals from all hash-verified batch files.
The planning estimates use the completed 512-question study. Results from the
running 896-question study had not been read when these estimates were made.

- [Paired raw-ledger precision audit](../outputs/stochastic-mathqa-official-validation-replication-v1-metal/PAIRED_PRECISION.json)
- [NIST paired-difference analysis](https://www.itl.nist.gov/div898/handbook/prc/section3/prc311.htm)
