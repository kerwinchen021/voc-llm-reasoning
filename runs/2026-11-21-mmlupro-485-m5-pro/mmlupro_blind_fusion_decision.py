"""Apply the frozen 112-token answer fusion with inference-visible features."""

import numpy as np

from mmlupro_blind_option_fusion import margin, vector
from voc_baseline.grading import numeric_value


def numerical_features(choices, scores, token_counts):
    numbers = [numeric_value(value) for value in choices]
    ordered = sorted(numbers)
    typical = ordered[len(ordered) // 2]
    sizes = np.log1p([abs(float(value)) for value in numbers])
    center = np.median(sizes)
    count_floor = min(token_counts)
    score_floor = max(scores)
    return np.asarray([
        [score - score_floor, count - count_floor, size - center, np.sign(float(number)),
         ordered.index(number) / (len(ordered) - 1), number > typical, number.denominator == 1]
        for number, score, count, size in zip(numbers, scores, token_counts, sizes, strict=True)
    ])


class BlindFusion:
    def __init__(self, registration):
        assert registration["route"] == "112"
        self.weight = registration["residual_weight"]
        self.threshold = registration["max_raw_rank_margin_for_blind"]
        self.models = {view: [
            (np.asarray(fit[view]["scale"]), np.asarray(fit[view]["weights"]))
            for fit in registration["rule"].values()
        ] for view in ("first", "112")}

    def option_scores(self, raw, features, stage):
        # Apply the residual separately before averaging to preserve the frozen arithmetic.
        return np.mean([raw + self.weight * ((features / scale).clip(-8., 8.) @ weight)
                        for scale, weight in self.models[stage]], axis=0)

    def first(self, choices, scores, token_counts):
        raw = np.asarray(scores)
        features = numerical_features(choices, raw, token_counts)
        output = self.option_scores(raw, features, "first")
        return features, int(np.argmax(output)), margin(output) <= self.threshold

    def after_short(self, raw, features, short_result):
        stencil = vector(short_result, len(raw))
        return int(np.argmax(self.option_scores(np.asarray(raw), np.c_[features, stencil], "112")))
