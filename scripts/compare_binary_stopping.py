"""Compare binary stopping rules on the same real, archived action outcomes."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.audit_budget_trial import audit_collection_budget
from scripts.audit_compare_study import digest, require
from scripts.budget_gain import canonical_state, choose, predictions
from voc_controller.gain_model import encode, predict_head
from voc_controller.pipeline import write_json
from voc_controller.state import State


SOURCE = Path("artifacts/budget-large-recovered-20261110")
OUTPUT = Path("artifacts/quality-speed-20261113/binary-stopping-replay.json")
CONTINUATION = 512
TOKEN_PRICE = 0.1


def binary_decisions(state, model):
    """Choose from a prefix only. All five rules share the same two legal actions."""
    if state.finish_reason not in ("length", "think_end"):
        raise ValueError("Expected a valid reasoning checkpoint")
    available = [0, CONTINUATION] if state.finish_reason == "length" else [0]
    state_data = state.to_dict()
    values = predictions(model, state_data)
    encoded = encode(canonical_state(state_data), model["encoder"])
    stop_confidence = float(predict_head(model["stop_head"], encoded)[0])
    return {
        "always_finalize": 0,
        "fixed512": max(available),
        "confidence": 0 if stop_confidence >= model["confidence_threshold"] else max(available),
        "gain_only": choose(values, available, CONTINUATION, 0., model["risk"], model["widths"]),
        "voc": choose(values, available, CONTINUATION, TOKEN_PRICE, model["risk"], model["widths"]),
    }


def estimate(observed, draws):
    return {"value": float(observed), "paired_question_95": np.quantile(draws, [.025, .975]).tolist()}


def compare(source=SOURCE):
    run = source / "run"
    audit = json.loads((source / "INTEGRITY_AUDIT.json").read_text())
    require(audit["status"] == "passed" and audit["train_test_questions_disjoint"] and
            audit["test"]["grades_reproduced"] and audit["saved_decisions_reproduced"],
            "Require the originally audited, graded trials")
    manifest, items, rollouts, checks = audit_collection_budget(run / "evaluation", "budget_evaluate")
    require(checks["sha256"] == audit["test"]["sha256"] and len(items) == 150 and
            manifest["model"]["enforce_eager"] and manifest["settings"]["repeats"] == 2,
            "Changed held-out subjects, samples, source bytes or runtime")
    weights_file = run / "controller.json"
    model = json.loads(weights_file.read_text())
    require(digest(weights_file) == audit["model_sha256"]["controller.json"] == manifest["frozen_controller_sha256"]
            and model["solver_model"] == manifest["model"] and model["sampling"] == manifest["run_config"]["sampling"],
            "Frozen controller or solver mismatch")

    # Make every decision from the checkpoint before indexing any branch outcome.
    choices = []
    for item in items:
        decision = binary_decisions(State.from_dict(item["state"]), model)
        require(all(decision[name] == item["policies"][archived]["budget"]
                    for name, archived in (("confidence", "Confidence_cap_512"),
                                           ("fixed512", "Fixed_512"), ("always_finalize", "Fixed_0"))),
                "Fixed or confidence control no longer matches its frozen implementation")
        choices.append(decision)
    branches = {(r["state_id"], r["budget"], r["repeat"]): r for r in rollouts}
    n = len(items)
    bootstrap = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=20000) / n
    metrics, answers, tokens, actions = {}, {}, {}, {}
    for policy in choices[0]:
        budgets = np.asarray([d[policy] for d in choices])
        correct = np.zeros((n, 2), dtype=bool)
        costs = np.zeros((n, 2), dtype=int)
        for i, item in enumerate(items):
            prefix_length = len(item["state"]["reasoning"])
            for repeat in range(2):
                branch = branches[item["state_id"], budgets[i], repeat]
                correct[i, repeat] = branch["correct"]
                costs[i, repeat] = prefix_length + branch["cost"]["generated_tokens"]
        metrics[policy] = dict(stopped=int((budgets == 0).sum()), continued=int((budgets > 0).sum()),
                               correct_draws=int(correct.sum()), accuracy=float(correct.mean()),
                               full_tokens_per_question=float(costs.mean()))
        answers[policy], tokens[policy], actions[policy] = correct, costs.mean(axis=1), budgets

    pairs = {}
    for reference in ("fixed512", "confidence", "gain_only"):
        candidate, baseline = answers["voc"], answers[reference]
        delta = 100 * (candidate.mean(axis=1) - baseline.mean(axis=1))
        cost, old_cost = tokens["voc"], tokens[reference]
        pairs[reference] = dict(
            changed_decisions=int((actions["voc"] != actions[reference]).sum()),
            newly_correct_draws=int((candidate & ~baseline).sum()),
            previously_correct_draws_lost=int((baseline & ~candidate).sum()),
            accuracy_difference_pp=estimate(delta.mean(), bootstrap @ delta),
            tokens_saved_percent=estimate(100 * (1 - cost.mean()/old_cost.mean()),
                                          100 * (1 - (bootstrap @ cost)/(bootstrap @ old_cost))))
    return dict(scope="Post-hoc single-checkpoint replay on the original B150 questions using archived "
                      "GPU outcomes. Two stochastic repeats per question. No new GPU or latency measurement.",
                cohort_questions=n, repeats_per_question=2, checkpoint_tokens=256,
                continuation_tokens=CONTINUATION, final_answer_cap=4096,
                model=manifest["model"], sampling=manifest["run_config"]["sampling"],
                output_token_price_per_1024=TOKEN_PRICE, confidence_threshold=model["confidence_threshold"],
                fitting_questions=len(model["training_questions"]), controller_sha256=digest(weights_file),
                audited_input_sha256=checks["sha256"], measurements=metrics, voc_vs_reference=pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = compare()
    write_json(args.output, result)
    print(json.dumps({"measurements": result["measurements"], "voc_vs_reference": result["voc_vs_reference"]}, indent=2))
