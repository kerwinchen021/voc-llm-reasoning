# MathQA transfer to questions with explicit units

The next reserved dataset contains 816 distinct author validation and
test questions whose five choices all use the same named unit. The
question states that unit explicitly and the grader uses the displayed
scalar magnitude. The exposure scan excludes matching groups from the
2,768 prior and currently running MathQA questions.

The current arithmetic policy admits 158 of the 816 questions in a blind
routing check, including 26 of 307 percentage questions. We develop a
second arithmetic route from author-training examples with choices in the
same unit. Each donor formula must reproduce its labeled magnitude on its
own question. Calibration and evaluation exclude every donor group that
matches either author's training-side evaluation set.

| Unit | Verified donor formulas | Calibration accuracy and coverage | Held training-side assessment |
| --- | ---: | ---: | ---: |
| Percent | 257 | 35/36 correct, 36/160 admitted | 33/33 correct, 33/160 admitted |
| Dollars | 78 | No route selected under the calibration rule | 15 of 160 questions had an exact candidate |

The frozen follow-up preserves admitted base routes. For remaining
percentage questions, it uses the verified percentage formulas with
minimum lexical similarity 0.22, consensus 0.8 and one distinct donor
group. In the blind set it adds 33 arithmetic admissions, reaching
191/816 total and 59/307 among percentage questions. These counts assess
coverage. The future paired model test measures correctness and complete
generation and timing costs on the reserved questions.

The full evaluation is registered with Original70, the frozen 640-token
cascade, and the same cascade with the percent route. The two cascade arms
are executed separately for the 30 hardware batches where route admissions
differ. They share a measured execution for batches where they take identical
paths. The program lookup and setup costs for both routes are measured and
included. A CPU preflight reproduced all 33 new route admissions before
any generation on this cohort.

- [Independent unit exposure audit](../research/stochastic_voc/mathqa-uniform-unit-extension-v1/EXPOSURE_AUDIT.json)
- [Training-side arithmetic evaluation](../outputs/stochastic-mathqa-unit-program-v1-development/AUDIT.json)
- [Frozen transfer route](../research/stochastic_voc/mathqa-uniform-unit-extension-v1/UNIT_ROUTE_ADDENDUM.json)
- [Online evaluation registration](../research/stochastic_voc/mathqa-uniform-unit-extension-v1/UNIT_ONLINE_REGISTRATION.json)
