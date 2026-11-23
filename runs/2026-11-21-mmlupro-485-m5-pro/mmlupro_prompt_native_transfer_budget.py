"""Bound how many 485 prompts must leave the frozen long path to meet the generation budget."""

from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from tokenizers import Tokenizer

from mmlupro_bounded_correction import CAP as RESTART_CAP
from mmlupro_cap320_mid_continuation_route import incorporate
from mmlupro_cap512_frozen_gate import predict
from mmlupro_cap512_mid_candidate import NAME as WEIGHTS
from mmlupro_early_stop_conditional_risk import complete_transfer
from mmlupro_first_pass_blind import NAME as FIRST, cost
from mmlupro_initial_cap_checkpoint import checked_batch, controls
from mmlupro_mixed_action_headroom import ACTIONS
from mmlupro_mixed_training_data import load
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-prompt-native-transfer-budget-development"
PHYSICAL = FIRST.removesuffix("-development") + "-physical-development"


def minimize_switches(saved, target):
    if np.all(target <= 0):
        return 0
    n = saved.shape[1]
    answer = milp(np.ones(n), integrality=np.ones(n), bounds=Bounds(0, 1),
        constraints=LinearConstraint(saved, target, np.inf))
    if answer.status == 2:
        return None
    assert answer.success
    use = answer.x > .5
    assert (saved[:, use].sum(axis=1) >= target).all()
    return int(use.sum())


def run(root):
    candidates = root / WEIGHTS
    weights_path = candidates / "FULL_DEV_WEIGHTS.json"
    candidate_audit = candidates / "AUDIT.json"
    weights = read(weights_path)
    assert portable_voc.hash_file(weights_path) == read(candidate_audit)["products"][weights_path.name]
    assert (weights["model"], weights["q"]) == (portable_voc.MODEL_SHA, portable_voc.Q_SHA)
    gate = weights["folds"]["0"]
    restart_caps = {"restart_short": RESTART_CAP, "blind_readout_224": 224}
    assert set(gate["restart"]["actions"]) <= restart_caps.keys()
    _, bank = load(root)
    names, panels = incorporate(root, bank)
    panel = complete_transfer(root, panels["485"])
    native_end = ACTIONS.index("end_with_384_recovery")
    assert set(gate["continuation"]["actions"]) <= set(names[:native_end])
    source, questions, seeds, batches = controls(root, "485")
    assert set(questions) == {qid for qid, _ in panel.keys}
    first_path = root / PHYSICAL / "AUDIT.json"
    first = read(first_path)
    header = read(first_path.with_name("manifest.json"))
    assert (header["status"], header["states"], header["errors"]) == ("complete", 192, 0)
    assert first["registration"] == header["registration"]
    assert len(first["receipts"]) == 24
    token_path = portable_voc.MODEL.with_name("tokenizer.json")
    assert portable_voc.hash_file(token_path) == first["registration"]["tokenizer"]
    tokenizer = Tokenizer.from_file(str(token_path))
    positions = {key: i for i, key in enumerate(panel.keys)}
    native, short, actions = {}, {}, {s: Counter() for s in seeds}
    for name, ids, seed, _, base, original in batches:
        key = f"485/{name}"
        saved = None
        if key in first["receipts"]:
            saved = checked_batch(root / PHYSICAL / key, first["receipts"][key])
            assert (saved["ids"], saved["seed"]) == (ids, seed)
        for i, (qid, row, prior) in enumerate(zip(ids, base["rows"], original["rows"], strict=True)):
            assert (qid, seed) == (row["id"], row["seed"]) == (prior["problem_id"], prior["seed"])
            case = qid, seed
            p = positions[case]
            question = questions[qid]
            menu = options(question["question"])
            width = max(len(tokenizer.encode(v + "}", add_special_tokens=False).ids) for v in menu)
            capped = bool(panel.eligible[p, 1])
            assert capped == ((row["answer"] or {}).get("finish_reason") == "length")
            if capped:
                possible = [names[a] for a in range(native_end) if panel.eligible[p, a]]
            elif row["answer"] is not None:
                possible = gate["restart"]["actions"]
            else:
                possible = ()
            action = predict(gate, weights["categories"], question, row, possible) if possible else "fixed_512"
            if action in restart_caps:
                lower = int(panel.ledger[p, 0, 1])
                upper = lower + restart_caps[action] + width
            else:
                action_index = names.index(action)
                assert panel.eligible[p, action_index]
                lower = upper = int(panel.ledger[p, action_index, 1])
            native[case] = (lower, upper)
            actions[seed][action] += 1
            assert int(panel.original[p, 1]) == prior["output_tokens"]
            for cap in (112, 224):
                if saved is None:
                    short[case, cap] = (1, cap + width)
                else:
                    generated = cost(saved["rows"][i], cap, question, tokenizer)[1]
                    short[case, cap] = (generated, generated)
    assert native.keys() == positions.keys()
    ids = sorted(questions)
    ordered = lambda data: np.asarray([[data[qid, seed] for qid in ids] for seed in seeds])
    expensive = ordered(native)
    target = np.asarray([int(panel.original[panel.seeds == seed, 1].sum()) // 2 for seed in seeds])
    result = {}
    for cap in (112, 224):
        cheap = ordered({key: short[key, cap] for key in native})
        lower, upper = expensive[:, :, 0], expensive[:, :, 1]
        result[cap] = dict(optimistic_switches=minimize_switches(lower - cheap[:, :, 0], lower.sum(axis=1) - target),
                           conservative_switches=minimize_switches(upper - cheap[:, :, 1], upper.sum(axis=1) - target))
    reference = {int(seed): dict(generation_budget=int(target[j]),
                    native_generation_lower=int(expensive[j, :, 0].sum()),
                    native_generation_upper=int(expensive[j, :, 1].sum()), actions=actions[seed])
                 for j, seed in enumerate(seeds)}
    sources = {**panel.sources, **source, **{str(p.relative_to(root)): portable_voc.hash_file(p)
        for p in (weights_path, candidate_audit, first_path)}}
    output = root / NAME
    output.mkdir(exist_ok=True)
    temporary = output / "AUDIT.next"
    temporary.write_text(json.dumps(dict(savings=result, reference=reference, sources=sources,
        runner=portable_voc.hash_file(Path(__file__)),
        scope="485 exposed replay, generation only. The original calibrated 477 model settles the native "
              "action. Most native outcomes use matched recorded costs. Unmeasured natural retry charges "
              "are bounded by their cap and longest answer option. The same 485 question has to switch "
              "in both seeds. Physical blind pilot receipts use exact paid generation; remaining blind "
              "costs range from one token to the registered cap plus the longest option. Optimization "
              "chooses with access to recorded costs, without modeling correctness. Its count is not a "
              "learned controller or an independent estimate."),
        indent=2) + "\n")
    temporary.replace(output / "AUDIT.json")
    print(json.dumps(dict(reference=reference, savings=result), indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
