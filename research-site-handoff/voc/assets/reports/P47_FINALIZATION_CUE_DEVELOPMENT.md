# Finalization cue on fixed native STOP states

We select 400 of the previously evaluated MathQA questions by question
hash and run 681 paired finalizations from their saved native STOP
states. Both arms use a 640-token cap and the same VERIFY and conditional
RESTART policy. The new arm starts its answer with a short cue to finish
the calculation using the existing reasoning.

| Finalization | Accuracy on the selected states | Full generated tokens per state | Measured component time |
| --- | ---: | ---: | ---: |
| Ordinary suffix | 57.12% | 651.66 | 1,358.30 s |
| Equation cue | 54.33% | 526.77 | 1,116.13 s |

The cue saves 19.16% of generated tokens and 17.83% of measured
finalization and terminal rescue time. It adds ten tokens to the
first finalization prompt. Its paired accuracy effect is −2.79 points
[−6.21, +0.59]. The seed effects are +0.87 and −6.55 points on the
selected states. The regenerated ordinary suffix agrees with 631 of
681 earlier full-batch grades and 503 original generated-token counts.

Substituting the cue on these selected states into the older
896-question policy raises total generated-token savings against
Original70 from 47.02% to 52.09%. Accuracy in this development
reconstruction is 62.78%, compared with the original policy's
63.34% and the measured 640-token cascade's 63.95%. The two seed
effects against Original70 are +1.67 and −2.79 points.

A learned cue gate uses only pre-finalization signals, including
the original Q scores and arithmetic evidence. Fitting and selecting
the rule on the full development cohort gives 50.25% token savings
with seed gains of +3.24 and +0.22 points. The question-grouped
out-of-fold reconstruction gives 49.93% token savings, with seed
gains of +2.57 and −0.89 points. The full-fit result motivates
confirmation, and the held-fold seed effect identifies the current
quality gap.

The ordinary suffix ends before the cap without an unambiguous legal
option on 53 states. The cue does so on 72. Nineteen of the paired
accuracy losses have this cue outcome. The current cascade checks
unresolved capped answers, which leaves an opportunity to measure
VERIFY after an invalid early completion while retaining RESTART.

The held-fold rule reaches 30 invalid early completions on its weaker
seed with exact required trace matches. Nine additional correct answers
on that seed would reach +0.10 points against Original70. This is a
count of eligible repair opportunities. The registered branch study will
measure how many are recovered and what they cost. A separate threshold
sensitivity fits its selection scores in inner question folds and
evaluates in outer folds. It returns the original 640-token cascade's
47.02% savings and weaker seed effect of −0.22 points.

Reusing the paid ordinary finalization whenever the selected cue ends
invalid recovers three correct answers on each seed of the held-fold
gate. Charging both attempts yields 48.92% generated-token savings
and seed effects of +2.90 and −0.56 points. This replay identifies the
cost of redoing the entire finalization. The registered invalid-EOS
study measures the less expensive VERIFY call on the same kind of
terminal state.

The cue development comparison acquires 453,842 additional generated
tokens after its saved native prefixes and takes 2,474.43 seconds of
measured component time. These totals include both finalization arms
and every terminal call. The grouped-fold cue reconstruction uses 27.25
fewer generated tokens per question than the ordinary cascade, with a
lower accuracy estimate on its weaker seed. A deployment break-even
calculation requires prospective accuracy and costs for the repaired
policy on the same workload.

- [681-context paired regrading](../outputs/stochastic-mathqa-finalization-cue-v1-development-metal/AUDIT.json)
- [Paired uncertainty and full-policy development reconstruction](../outputs/stochastic-mathqa-finalization-cue-v1-development-metal/PAIRED_AUDIT.json)
- [Question-grouped selective gate](../outputs/stochastic-mathqa-finalization-cue-v1-development-metal/SELECTIVE_CUE_AUDIT.json)
- [Response validity and paired changes](../outputs/stochastic-mathqa-finalization-cue-v1-development-metal/FINAL_ANSWER_DIAGNOSTIC.json)
- [Exact early-completion repair opportunities](../outputs/stochastic-mathqa-finalization-cue-v1-development-metal/SELECTIVE_CUE_EARLY_EOS_OPPORTUNITY.json)
- [Paired ordinary-finalization retry replay](../outputs/stochastic-mathqa-finalization-cue-v1-development-metal/INVALID_CUE_RETRY_REPLAY.json)
- [Additional cue development acquisition costs](../outputs/stochastic-mathqa-finalization-cue-v1-development-metal/CUE_ACQUISITION_COST.json)
