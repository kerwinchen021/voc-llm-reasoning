# Question wording overlap and a separate math cohort

The 896-question MathQA evaluation excludes repeated question identifiers,
known aliases, and prior evaluation groups. A separate analysis compares
the number-masked wording in each held prompt with author training, older
evaluations, and other questions in the same cohort. At word-trigram
Jaccard similarity of 0.85 or higher, 636 questions have a near match.
The author training split accounts for 635. The original Q estimator was
trained on GSM8K. The arithmetic route uses formulas verified against
MathQA training data.

The arithmetic route admits 204 of 636 questions in the high-overlap group
and 95 of 260 in the lower-overlap group. The complete cascade saves 46.47%
and 48.41% of generated tokens in those groups. The paired accuracy
effects are −0.55 points [−3.29, +2.20] and +3.46 points [−1.34, +8.33],
respectively. The primary comparison keeps all 896 questions.

On the earlier 512-question run with the 768-token cap, a retrospective
application of the same wording screen finds +3.08 points
[−3.08, +9.23] and 49.08% generated-token savings on the 130 lower-overlap
questions. The 382 high-overlap questions show +1.96 points
[−1.18, +5.10] and 41.11% generated-token savings. The earlier result
supports running the larger transfer comparison, with wide uncertainty
on accuracy when wording differs.

The explicit-unit follow-up has 155 lower-overlap questions out of 816
under the same threshold. Twenty-six of the 33 additional percent
template admissions are in its higher-overlap group. This sensitivity
screen was frozen using wording alone before examining results, and the
run still measures the entire held cohort.

A second dataset contributes 600 math questions from the official MMLU-Pro
test split. Each retained question has at least four distinct exact
numeric options and no near match to a MathQA author split, GSM8K, the
MMLU-Pro development prompts, or another retained question. It keeps all
original options and asks for the numerical value. Accuracy will refer to
this adapted scalar subset. The portability check will compare reasoning
controls on the complete choice set, which often contains ten options.
This cohort has no generated results.

- [Frozen MathQA wording sensitivity](../research/stochastic_voc/mathqa-official-validation-extension-v1/NEAR_DUPLICATE_ADDENDUM.json)
- [896-question wording results](../outputs/stochastic-mathqa-official-validation-extension-v1-metal/NEAR_DUPLICATE_SENSITIVITY.json)
- [Retrospective 512-question comparison](../outputs/stochastic-mathqa-official-validation-replication-v1-metal/RETROSPECTIVE_OVERLAP_SENSITIVITY.json)
- [Explicit-unit wording registration](../research/stochastic_voc/mathqa-uniform-unit-extension-v1/WORDING_ADDENDUM.json)
- [MMLU-Pro cohort and source hashes](../research/stochastic_voc/mmlupro-numeric-math-v1/EXPOSURE_AUDIT.json)
- [MMLU-Pro benchmark paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/ad236edc564f3e3156e1b2feafb99a24-Abstract.html)
- [MMLU-Pro author release](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro)
