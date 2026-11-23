"""Cover the exposed 485 development cohort with independently batched cheap first passes."""

from collections import Counter, defaultdict
import fcntl
from pathlib import Path
import sys
from time import perf_counter

from tokenizers import Tokenizer

from mathbench_choice_readout import load_score_module
from mmlupro_blind_restart import CAPS, measure
from mmlupro_first_pass_blind import NAME as FIRST, add_result, cost
from mmlupro_initial_cap_checkpoint import checked_batch, controls
from mmlupro_near_cap_readout import NAME as NEAR
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-first-pass-blind-485-development"
PHYSICAL = FIRST.removesuffix("-development") + "-physical-development"


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic

    prior_path = root / PHYSICAL / "AUDIT.json"
    old, checkpoint = read(prior_path), read(prior_path.with_name("manifest.json"))
    assert (checkpoint["status"], checkpoint["states"], checkpoint["errors"]) == ("complete", 192, 0)
    assert old["registration"] == checkpoint["registration"]
    near_path = root / NEAR / "AUDIT.json"
    anchor = read(near_path)
    sources, questions, seeds, batches = controls(root, "485")
    assert sources == anchor["registration"]["sources"]["485"]
    seal = portable_voc.hash_file(portable_voc.CROSS)
    plan = portable_voc.verify_inputs(portable_voc.CROSS, seal)
    dev = portable_voc.verify_inputs(REG, portable_voc.hash_file(REG))
    assert plan["original"] == dev["original"]
    scorer_path = portable_voc.source_path(dev["scorer_path"])
    token_path = portable_voc.MODEL.with_name("tokenizer.json")
    tokenizer = Tokenizer.from_file(str(token_path))
    assert portable_voc.hash_file(scorer_path) == old["registration"]["scorer"]
    assert portable_voc.hash_file(token_path) == old["registration"]["tokenizer"]
    reused = {p: h for p, h in old["receipts"].items() if p.startswith("485/")}
    assert len(reused) == 12 and old["registration"]["blind_runner"] == portable_voc.hash_file(
        Path(measure.__code__.co_filename))
    protocol = dict(registration=seal, prior=portable_voc.hash_file(prior_path), source=sources,
        anchors=portable_voc.hash_file(near_path), model=portable_voc.MODEL_SHA, q=portable_voc.Q_SHA,
        scorer=portable_voc.hash_file(scorer_path), tokenizer=portable_voc.hash_file(token_path),
        caps=list(CAPS), runner=portable_voc.hash_file(Path(__file__)), blind_runner=old["registration"]["blind_runner"])
    folder = root / NAME
    target = folder / "batches"
    target.mkdir(parents=True, exist_ok=True)
    status = folder / "manifest.json"
    with (folder / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        before = read(status) if status.is_file() else dict(registration=protocol, started=utc(), batches={})
        assert before["registration"] == protocol
        known = dict(before["batches"])
        if before.get("status") == "complete":
            report = read(folder / "AUDIT.json")
            assert report["registration"] == protocol and report["batches"] == known
            assert all(portable_voc.hash_file(root / row["path"]) == row["sha256"] for row in known.values())
            return
        state = dict(registration=protocol, started=before["started"], status="running", states=0,
                    target=970, measured=0, reused=0, errors=0, batches=known)
        atomic(status, state)
        try:
            backend, q, bank = v60.gate.backend_for(portable_voc.CROSS, plan)
            assert q.sha256 == portable_voc.Q_SHA and bank.keys() == questions.keys()
            scorer = load_score_module(scorer_path)
            warm = backend.prepare("What is two plus three?")
            backend.generate_many([(warm, 24, 103329 + i, True) for i in range(8)])
            observed = set()
            totals = defaultdict(lambda: defaultdict(Counter))
            for name, ids, seed, _, _, original in batches:
                assert seed in seeds
                key = f"485/{name}"
                native_hash = anchor["batches"][key]
                if key in reused:
                    path = root / PHYSICAL / key
                    block = checked_batch(path, reused[key])
                    state["reused"] += len(ids)
                else:
                    path = target / name
                    if name in known:
                        assert str(path.relative_to(root)) == known[name]["path"]
                        block = checked_batch(path, known[name]["sha256"])
                    else:
                        if not path.is_file():
                            begun = perf_counter()
                            drafts, elapsed = measure(backend, v60.short, scorer, bank, dict(ids=ids, seed=seed),
                                                      selected=[True] * len(ids))
                            atomic(path, dict(ids=ids, seed=seed, rows=drafts, timing=elapsed, anchor=native_hash,
                                              wall_seconds=perf_counter() - begun))
                        block = read(path)
                    state["measured"] += len(ids)
                assert (block["ids"], block["seed"], block["anchor"]) == (ids, seed, native_hash)
                total = totals[seed]
                total["timing"].update(block["timing"])
                total["timing"]["wall_seconds"] += block["wall_seconds"]
                for qid, row, control in zip(ids, block["rows"], original["rows"], strict=True):
                    case = qid, seed
                    assert case == (control["problem_id"], control["seed"]) and case not in observed
                    observed.add(case)
                    add_result(total["original70"], (control["correct"], control["output_tokens"],
                                                      control["input_tokens_submitted"]))
                    for cap in CAPS:
                        result = cost(row, cap, questions[qid], tokenizer)
                        category = total[f"blind_{cap}"]
                        add_result(category, result)
                        category["direct_box"] += int(row["profiles"][str(cap)]["direct_choice"] is not None)
                known[name] = dict(path=str(path.relative_to(root)), sha256=portable_voc.hash_file(path))
                state.update(states=len(observed), updated=utc())
                atomic(status, state)
                if len(known) % 4 == 0 or len(observed) == state["target"]:
                    print({k: state[k] for k in ("states", "target", "measured", "reused", "errors")}, flush=True)
            assert (len(observed), state["reused"], state["measured"], len(known)) == (970, 96, 874, 122)
            assert observed == {(qid, seed) for qid in questions for seed in seeds}
            atomic(folder / "AUDIT.json", dict(registration=protocol, batches=known, by_seed=totals,
                scope="Full exposed 485 development panel, preserving registered questions, seeds and full "
                      "physical group layout. The earlier 96 full-group pilot states are reused exactly. "
                      "112 uses the observed native prefix of the 224 draw, with separate numerical "
                      "readout where needed. Only one chosen blind profile is charged in each ledger; "
                      "collection timing includes both readouts and separate sessions. No fresh questions."))
            state["status"] = "complete"
        except BaseException as error:
            state.update(status="interrupted", detail=f"{type(error).__name__}: {error}", errors=1)
            raise
        finally:
            state["updated"] = utc()
            atomic(status, state)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
