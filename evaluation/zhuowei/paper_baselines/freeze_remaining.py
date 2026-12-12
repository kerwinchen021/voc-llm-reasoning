"""Attach development-only fitted weights and case-level provenance to the five stream descriptors."""
import json
from pathlib import Path

from run_remaining import STUDY, ROOT, digest

PUBLISHED_METHODS = {
    "lynx": ("LYNX", "At newline boundaries, threshold a logistic probe for correctness of a forced answer. "
             "Select the threshold on separate calibration questions with empirical degradation limit 5% among correct full answers.",
             "https://arxiv.org/abs/2512.05325"),
    "terminator": ("TERMINATOR", "Check each answer position. Stop when a logistic probe for prior appearance of the "
                   "eventual answer in the generated text reaches 0.90.", "https://arxiv.org/abs/2603.12529"),
    "thought_calibration": ("Thought Calibration", "Check each position for agreement between a forced boxed answer "
                            "and the terminal answer. Select the threshold with up to 10% empirical disagreement "
                            "over development calibration attempts.", "https://aclanthology.org/2025.emnlp-main.722/"),
    "belt": ("BELT", "Every 16 answer tokens, compare predicted correctness now and at the end, charging predicted "
             "remaining tokens at price 0.20 per 1,024 tokens.", "https://arxiv.org/abs/2610.30450"),
    "os_pruner": ("OS-Pruner", "At newline boundaries, compare forced-answer success with fitted continuation values. "
                  "Use eight iterations of fitted Q evaluation and price 0.80 per 1,024 tokens.",
                  "https://arxiv.org/abs/2607.11089"),
}


def main():
    bundle_file = STUDY / "stream_models.json"
    bundle = json.loads(bundle_file.read_text())
    fit, cal = set(bundle["training_ids"]), set(bundle["calibration_ids"])
    holdout = set((ROOT / "evaluation/zhuowei/holdout50/selected_ids.txt").read_text().splitlines())
    if len(fit) != 16 or len(cal) != 8 or fit & cal or holdout & (fit | cal):
        raise ValueError("Unexpected training, calibration or holdout membership.")
    weights = {str(bundle_file.relative_to(ROOT)): digest(bundle_file)}
    pca = Path(".cache/v68-eval-src-585a68e/controller/v68/model/pca.pt")
    weights[str(pca)] = digest(ROOT / pca)
    path = STUDY / "methods.json"
    methods = json.loads(path.read_text())
    for m, (name, desc, link) in PUBLISHED_METHODS.items():
        item = dict(name=name + " · MATH development refit", description=desc + f" Frozen decision threshold: {bundle['thresholds'][m]:g}.",
                    source=link, timing_kind="online_measured", frozen_artifacts=weights,
                    adaptation="Local refit of the team's v60 answer-stream adaptation on 16 MATH development questions, "
                               "with 8 separate questions for calibration and two seeds each. Uses Qwen3-0.6B, "
                               "64 sampled thinking tokens, up to 512 greedy answer tokens and 134 causal features. "
                               "A forced answer includes a fresh prefix prefill and up to 16 boxed readout tokens.",
                    dependencies=["evaluation/zhuowei/paper_baselines/deer.py", "evaluation/zhuowei/paper_baselines/stream_rules.py"])
        if m in methods and methods[m] != item:
            raise ValueError("A previously frozen descriptor differs for " + m)
        methods[m] = item
    tmp = path.with_suffix(".new")
    tmp.write_text(json.dumps(methods, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


if __name__ == "__main__":
    main()
