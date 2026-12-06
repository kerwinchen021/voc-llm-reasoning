# v68 token-first on 400 MATH-500 questions

[All 800 attempts](all_800.csv) contain two inference seeds per question, 103303 and 103307. Each row records the question ID, model prediction, correctness, tokens, timing, split and source cohort.

| Split | Distinct questions | Attempts | Correct |
| --- | ---: | ---: | ---: |
| Formal test | 373 | 746 | 314 |
| Development | 24 | 48 | 24 |
| Supplemental | 3 | 6 | 5 |

The formal test accuracy was 42.09%. The supplement uses the three remaining questions outside the legacy 100-question archive that had no token-first result. The [17-method comparison](../v68-remaining-baselines/RESULTS.md) uses the same 50 questions for every configuration.
