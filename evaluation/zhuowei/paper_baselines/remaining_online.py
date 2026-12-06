"""The team's s1 upper-budget and CoDE-Stop configurations on local MATH-500.

The protocol and tuned/default labels come from commit
c80920308ffbae6075c45530bca4c86f3504eb36, ext-baselines-a/analysis/
eval_external.py and EXT_A_RESULTS.md. The s1 setting is the B=320 upper-bound
intervention on frozen Qwen3. CoDE-Stop uses the team's confidence-ramp and
degeneration rules with its hesitation checkpoints. Sources:
https://arxiv.org/abs/2501.19393 and https://arxiv.org/abs/2604.04930.

Both execute independently through the same native sampler and 24-token greedy
boxed readout as DEER. All emitted thinking, hesitation lookahead and probes
are billed. The returned seconds are synchronized standalone elapsed time.
"""

import math

from .deer import DeerRule, THINK_CAP, solve_native


S1 = "s1_b320"
CODE_STOP = "code_stop_default"
METHODS = (S1, CODE_STOP)
S1_BUDGET = 320
INITIAL_THRESHOLD = 0.95
MIN_THRESHOLD = 0.90
LOW_CONFIDENCE = 0.55
DEGENERATION_THRESHOLD = 9.5


class UpperBudget:
    def checkpoint(self, tokens, tokenizer):
        if len(tokens) == S1_BUDGET:
            return S1_BUDGET
        return None

    def accept(self, readout):
        return True


class CodeStopRule(DeerRule):
    """Use the same hesitation cues as DEER and the team's CoDE-Stop gate."""

    def __init__(self):
        super().__init__()
        self.checks = 0
        self.low_confidence_depths = []

    def accept(self, readout):
        ln_probs = readout["log_probs"]
        confidence = sum(math.exp(lp) for lp in ln_probs) / len(ln_probs) if ln_probs else 0.0
        depth = readout["depth"]
        if confidence < LOW_CONFIDENCE:
            self.low_confidence_depths.append(depth)
        degeneration = sum(math.log(depth / old_depth) + 1 for old_depth in self.low_confidence_depths)
        threshold = INITIAL_THRESHOLD if self.checks == 0 else MIN_THRESHOLD
        self.checks += 1
        confident = readout["answer"] is not None and confidence >= threshold
        degenerate = degeneration >= DEGENERATION_THRESHOLD
        readout.update(mean_probability=confidence, confidence_threshold=threshold,
                       degeneration_score=degeneration, confidence_gate=confident, degeneration_gate=degenerate)
        return confident or degenerate


def run_method(ctl, question, seed, method):
    if method == S1:
        result = solve_native(ctl, question, seed, rule=UpperBudget())
        if result["action"] == "stop":
            result["action"] = "cap"
        result["paper_audit"].update(thinking_cap=S1_BUDGET, setting="team_tuned_upper_budget")
    elif method == CODE_STOP:
        result = solve_native(ctl, question, seed, rule=CodeStopRule())
        result["paper_audit"].update(thinking_cap=THINK_CAP, setting="team_default", initial_threshold=INITIAL_THRESHOLD,
                                     minimum_threshold=MIN_THRESHOLD, ramp_steps=1, low_confidence=LOW_CONFIDENCE,
                                     degeneration_threshold=DEGENERATION_THRESHOLD)
    else:
        raise ValueError(f"Unknown external method: {method!r}")
    result["paper_audit"]["timing_kind"] = "standalone_online"
    return result
