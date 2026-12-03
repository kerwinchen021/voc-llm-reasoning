# Fresh MATH-500 evaluation protocol

## Cohort and boundary

The primary cohort is 50 MATH-500 test questions from
`HuggingFaceH4/MATH-500` revision
`6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be`. Selection is deterministic:
retain original dataset order, remove the 50 initial and 50 hard-question IDs
in [the archive](archive/README.md), shuffle the remaining 400 with Python
`random.Random(20261130)`, and take the first 50. The selected ID SHA-256 is
`769b50dd82d75dccc425a34c98778cf10120e68bfbbf29a2654408b05a66987b`.
The cohort has 8/11/11/7/13 questions at Levels 1/2/3/4/5. The selector
checks the full ordered dataset ID hash and refuses to rewrite a different
existing selection.

These IDs must not be used for controller training, probe fitting, threshold
selection, or baseline choice. The earlier 100 questions remain a historical
study and must not be pooled into a new final-model accuracy claim.

## Comparison

The primary comparison is the frozen final controller against a
budget-matched fixed inference policy using the **same frozen reasoner**.
Set the fixed policy's budget and all policy thresholds using development
data only. Also report fixed-budget CoT and confidence-based early stopping
when their implementations are available; identify any metacognitive baseline
used by the team. Do not substitute v60's four-option late-choice scores for
open-answer MATH-500 results.

Run every method on identical question/seed pairs. Use seeds 103303 and
103307 unless the final runner requires a different pair; record that pair
before reading holdout outcomes. Keep inference settings, hardware, model
revision, answer format, and scoring rule fixed across methods. Run a
separate 2–3-question smoke check before spending the holdout.

## Metrics and report

Grade final answers with `math-verify[antlr4_13_2]==0.9.0` and the archived boxed-answer
extraction rule. Missing or malformed final answers count as wrong. Grader
exceptions require investigation before reporting. Average repeats within
each question first; questions are the independent units.

Report per-method accuracy, generated tokens, submitted input plus generated
tokens, wall seconds, controller overhead, and tool use. For each baseline,
report paired accuracy difference in percentage points and token/time savings
with 95% question-bootstrap intervals. Preserve per-attempt answers, action
traces, grade status, and cost records. State the model and policy commit,
the exact question manifest hash, and any deviations from this protocol.
Action-value calibration and oracle regret need saved value predictions and
paired outcomes for the available actions. Report them only when those records
exist; a single selected action cannot establish either metric.

## Integration dependency

The present VoC-S `gated.py` is an offline replay over saved development
samples. The final run requires an online path for new MATH-500 questions and
a frozen fitted probe checkpoint (including its normalization/projection and
weights). Until those artifacts are supplied, this protocol and scorer are
ready, but no final-controller result exists.

