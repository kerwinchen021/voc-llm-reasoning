"""Dynasor-CoT answer-agreement baseline for the team's native-thinking experiment.

At each 64-token boundary, probe the current reasoning prefix for a short answer.
Stop after three consecutive probes return the same nonempty answer. On MATH-500,
answers are compared as extracted LaTeX strings with surrounding whitespace
removed. The solver bills probe generation even when reasoning continues.

This implements the team’s I=64, k=3 replay setting. The separate hesitation
validation and serving scheduler in the authors’ system are outside this setting.
"""

from dataclasses import dataclass


METHOD = "dynasor_i64_k3"
INTERVAL = 64
AGREEMENT = 3


@dataclass
class DynasorRule:
    previous_answer: str | None = None
    consecutive: int = 0

    def checkpoint(self, tokens, tokenizer):
        position = len(tokens)
        # The common solver owns the final readout at the 1,024-token cap.
        if 0 < position < 1024 and position % INTERVAL == 0:
            return position
        return None

    def accept(self, readout):
        answer = (readout["answer"] or "").strip()
        if not answer:
            self.previous_answer = None
            self.consecutive = 0
            return False
        if answer == self.previous_answer:
            self.consecutive += 1
        else:
            self.previous_answer = answer
            self.consecutive = 1
        return self.consecutive >= AGREEMENT


def solve(ctl, question, seed):
    from .deer import solve_native

    return solve_native(ctl, question, seed, rule=DynasorRule())
