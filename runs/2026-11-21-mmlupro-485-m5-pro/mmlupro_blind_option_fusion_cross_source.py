"""Select blind-option fusion with entire 477/485 development sources held out."""

import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from mmlupro_blind_option_fusion import (
    EXTENSIONS, PENALTIES, ROUTES, VIEWS, WEIGHTS, attach, choose, outcome, predict,
)
from mmlupro_blind_option_vectors import NAME as EARLIER, atomic
from mmlupro_legacy_blind_option_vectors import NAME as LEGACY
from mmlupro_option_rank_transfer import fit, source_cases, target_cases
from mmlupro_rank_across_legacy_panels import legacy_cases
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlu-author-dev-blind-fusion-cross-source"


def attach_receipts(cases, receipt):
    for case in cases:
        key = f'{case["id"]}/{case["seed"]}'
        attach(case, receipt["cases"][key])


def calibrate(panels, transfer, transfer_reference):
    trials = [(mode, threshold, extension)
              for mode in VIEWS
              for threshold in ((0.,) if mode == "first" else ROUTES)
              for extension in (EXTENSIONS if mode == "112_then_224" else (None,))]
    best = {}
    for penalty in PENALTIES:
        fits = {name: {view: fit(cases, view, penalty) for view in VIEWS}
                for name, (cases, _) in panels.items()}
        for weight in WEIGHTS:
            estimates = {}
            for name, (rows, _) in panels.items():
                other, = [model for key, model in fits.items() if key != name]
                estimates[name] = predict(rows, [other] * len(rows), weight)
            for mode, threshold, extension in trials:
                proof = {}
                for name, (rows, reference) in panels.items():
                    choices = list(choose(rows, estimates[name], mode, threshold, extension))
                    proof[name] = outcome(rows, reference, choices)
                per_seed = [value for scores in proof.values() for value in scores.values()]
                saving = min(value["generated_saving_pct"] for value in per_seed)
                if saving < 50.:
                    continue
                gain = min(value["delta_pp"] for value in per_seed)
                utility = (gain, saving, -sum(value["starts"] for value in per_seed), -weight)
                if mode not in best or utility > best[mode][0]:
                    best[mode] = (utility, penalty, weight, threshold, extension, proof)
    selected = max(best, key=lambda mode: best[mode][0])
    results = {}
    for mode, (utility, penalty, weight, threshold, extension, proof) in best.items():
        fits = [{view: fit(cases, view, penalty) for view in VIEWS} for cases, _ in panels.values()]
        models = [predict(transfer, [model] * len(transfer), weight) for model in fits]
        ensemble = [[np.mean([estimates[i][j] for estimates in models], axis=0) for j in range(len(VIEWS))]
                    for i in range(len(transfer))]
        choices = list(choose(transfer, ensemble, mode, threshold, extension))
        results[mode] = dict(penalty=penalty, weight=weight, extension=extension,
            route_at_or_below=threshold if np.isfinite(threshold) else "always",
            worst_source_delta_pp=utility[0], worst_source_generated_saving_pct=utility[1], source_holdouts=proof,
            target=outcome(transfer, transfer_reference, choices),
            target_picks={f'{row["id"]}/{row["seed"]}': dict(option=index, output=output, input=submitted, action=action)
                          for row, (index, output, submitted, action) in zip(transfer, choices, strict=True)})
    return selected, results


def run(root):
    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    early, early_reference, early_binding = source_cases(root, tokenizer)
    legacy, legacy_reference, legacy_binding = legacy_cases(root, tokenizer)
    target, target_reference, target_binding = target_cases(root, tokenizer)
    question_sets = [{case["id"] for case in rows} for rows in (early, legacy, target)]
    assert all(left.isdisjoint(right) for i, left in enumerate(question_sets) for right in question_sets[i + 1:])
    earlier_file, legacy_file = (root / panel / "AUDIT.json" for panel in (EARLIER, LEGACY))
    earlier_receipt, legacy_receipt = read(earlier_file), read(legacy_file)
    assert earlier_receipt["states"] == len(early) + len(target) and earlier_receipt["errors"] == 0
    assert legacy_receipt["states"] == len(legacy) and legacy_receipt["errors"] == 0
    for binding, receipt in ((early_binding | target_binding, earlier_receipt), (legacy_binding, legacy_receipt)):
        assert all(receipt["binding"]["sources"][name] == digest for name, digest in binding.items())
    for cases, receipt in ((early, earlier_receipt), (legacy, legacy_receipt), (target, earlier_receipt)):
        attach_receipts(cases, receipt)
    selected, results = calibrate({"477": (early, early_reference), "485": (legacy, legacy_reference)},
                                  target, target_reference)
    folder = root / NAME
    folder.mkdir(exist_ok=True)
    sources = early_binding | legacy_binding | target_binding
    sources.update({str(path.relative_to(root)): portable_voc.hash_file(path) for path in (earlier_file, legacy_file)})
    atomic(folder / "AUDIT.json", dict(independent=False, selected=selected, experiments=results,
        source_states={"477": len(early), "485": len(legacy)}, target_states=len(target), sources=sources,
        runner_sha256=portable_voc.hash_file(Path(__file__)),
        scope="Calibrate route and option scores using two disjoint historical panels, each fully out of source. "
        "Transfer their mean option scores to separate exposed development questions. Charge both readouts "
        "and the resumed prefix for two-stage policies, plus the final changed answer. No new generation."))
    print(json.dumps(dict(selected=selected, results={
        mode: {key: value for key, value in result.items() if key != "target_picks"}
        for mode, result in results.items()}), indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
