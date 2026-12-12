"""Frozen MATH development-set probes for five v60 answer-stream adaptations.

LYNX and Thought Calibration use separately calibrated thresholds. TERMINATOR
checks for prior appearance of the final answer. BELT compares an immediate
answer against continuing to the end. OS-Pruner compares it with fitted
continuation utility at the next newline. A model bundle records development
question IDs, label counts, chosen thresholds and fitted coefficients.
"""

import numpy as np


METHODS = ("lynx", "terminator", "thought_calibration", "belt", "os_pruner")
PRICE_BELT = 0.20
PRICE_OS = 0.80
THRESHOLD_TERMINATOR = 0.90
SCALE_TOKENS = 1024.0


def eligible(method, depth, newline):
    if method not in METHODS:
        raise ValueError(f"Unknown stream method {method!r}")
    if method in ("lynx", "os_pruner"):
        return bool(newline)
    if method == "belt":
        return depth % 16 == 0
    return True


def head_value(head, standardized):
    return standardized @ np.asarray(head["coef"]) + head["intercept"]


def probability(head, standardized):
    logits = np.clip(head_value(head, standardized), -35, 35)
    return 1 / (1 + np.exp(-logits))


def scores(model, method, x):
    """Compute an exit score only from the current causal feature vector(s)."""
    z = (np.asarray(x, dtype=np.float64) - model["mean"]) / model["scale"]
    heads = model["heads"]
    if method == "lynx":
        return probability(heads["correct_now"], z)
    if method == "thought_calibration":
        return probability(heads["same_as_end"], z)
    if method == "terminator":
        return probability(heads["final_seen"], z)
    now = probability(heads["correct_now"], z)
    if method == "belt":
        full = probability(heads["correct_end"], z)
        remaining = np.clip(head_value(heads["remaining_over_1024"], z), 0, 1)
        return now - full + model["belt_price"] * remaining
    if method == "os_pruner":
        return now - head_value(heads["continue_q"], z)
    raise ValueError(f"Unknown stream method {method!r}")


def should_stop(model, method, x_t, newline, depth):
    if not eligible(method, depth, newline):
        return False
    return bool(scores(model, method, x_t) >= model["thresholds"][method])
