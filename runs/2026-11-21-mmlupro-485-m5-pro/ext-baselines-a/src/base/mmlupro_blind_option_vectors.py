"""Recover complete answer score vectors from the paid 112/224-token blind drafts."""

import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from mmlupro_author_blind_fallback import NAME as RECENT
from mmlupro_author_cap_development import NAME as PRIMARY
from mmlupro_blind_restart import CAPS, PROMPT
from mmlupro_cap384_blind_recourse import NAME as HISTORIC
from mmlupro_exact_correction import stem
from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_incremental_readout_development import log_scores
from mmlupro_option_rank_transfer import source_cases, target_cases
from mmlupro_route_confirmation import REG, options
from mmlupro_v60_submitted_audit import read
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
import portable_voc


NAME = "mmlupro-blind-option-vectors"


def capture(backend, problem, draw):
    prompt = backend.prepare_control(stem(problem.question) + "\n\n" + PROMPT)
    assert len(prompt) == draw["prompt_tokens"]
    offered = options(problem.question)
    choice_tokens = [backend.encode(value + "}") for value in offered]
    cue = ("\n\nThe numerical choices are " + ", ".join(offered)
           + ". Select the value best supported by the calculation. Final answer: " + r"\boxed{")
    suffix = backend.encode(cue)
    vector, verified = {}, {}
    elapsed = {}
    for cap in CAPS:
        started = perf_counter()
        label = str(cap)
        profile = draw["profiles"][label]
        token_ids = draw["draw"]["token_ids"]
        draft = token_ids[:cap]
        assert len(draft) == profile["generated"] and len(prompt) == profile["submitted"]
        direct = profile["direct_choice"]
        if direct is not None:
            assert direct in offered
            vector[label] = dict(choice=offered.index(direct), scores=None, margin=None,
                                 generated=0, submitted=0)
        else:
            if draw["draw"]["finish_reason"] == "eos" and len(token_ids) <= cap:
                draft = draft[:-1]
            context = prompt + draft + suffix
            scores = log_scores(backend, context, choice_tokens)
            first, second = np.argsort(-scores, kind="stable")[:2]
            margin = float(scores[first] - scores[second])
            submission = len(context) + len(offered) * (max(map(len, choice_tokens)) - 1)
            expected = profile["readout"]
            assert (offered[first], len(choice_tokens[first]), submission) == (
                expected["choice"], expected["generated"], expected["submitted"])
            assert np.isclose(margin, expected["margin"], atol=1e-5, rtol=0)
            vector[label] = dict(choice=int(first), scores=scores.tolist(), margin=margin,
                                 generated=expected["generated"], submitted=submission)
        verified[label] = dict(draft_generated=profile["generated"], draft_submitted=profile["submitted"])
        elapsed[label] = perf_counter() - started
    return dict(options=offered, profiles=vector, draft=verified, vector_seconds=elapsed)


def atomic(path, content):
    stage = path.with_suffix(".next")
    stage.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")
    stage.replace(path)


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60

    tokenizer_path = portable_voc.MODEL.with_name("tokenizer.json")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    source, _, bindings = source_cases(root, tokenizer)
    target, _, recent_bindings = target_cases(root, tokenizer)
    assert {case["id"] for case in source}.isdisjoint(case["id"] for case in target)
    old, recent = (root / panel / "AUDIT.json" for panel in (HISTORIC, RECENT))
    archive = read(old)
    drawn = {}
    for name, digest in archive["batches"].items():
        batch = checked_receipt(old.parent / "batches" / name, digest)
        for key, row in zip(batch["ids"], batch["rows"], strict=True):
            if row is not None:
                identity = f'{key}/{batch["seed"]}'
                assert identity not in drawn
                drawn[identity] = row
    assert len(drawn) == archive["attempts"] == 273 and drawn.keys().isdisjoint(read(recent)["cases"])
    drawn.update(read(recent)["cases"])
    registration = portable_voc.hash_file(REG)
    backend, q, bank = v60.gate.backend_for(REG, portable_voc.verify_inputs(REG, registration))
    assert q.sha256 == portable_voc.Q_SHA
    roster = root / PRIMARY / "cohort.jsonl"
    assert read(roster.parent / "AUDIT.json")["binding"]["roster_sha256"] == portable_voc.hash_file(roster)
    panel, _ = load_problems(DataConfig(source="jsonl", split="train", partition="all", limit=None, path=str(roster)))
    assert bank.keys().isdisjoint(problem.id for problem in panel)
    bank.update({problem.id: problem for problem in panel})
    sources = {**bindings, **recent_bindings}
    sources.update({str(path.relative_to(root)): portable_voc.hash_file(path) for path in (old, recent, roster)})
    binding = dict(sources=sources, tokenizer_sha256=portable_voc.hash_file(tokenizer_path),
                   registration_sha256=registration, model_sha256=portable_voc.MODEL_SHA,
                   runner_sha256=portable_voc.hash_file(Path(__file__)),
                   readout_sha256=portable_voc.hash_file(Path(log_scores.__code__.co_filename)))
    output = root / NAME
    output.mkdir(exist_ok=True)
    checkpoint = output / "CHECKPOINT.json"
    if checkpoint.exists():
        saved = read(checkpoint)
        assert saved["binding"] == binding
        cases = saved["cases"]
    else:
        cases = {}
    for index, case in enumerate(source + target, 1):
        key = f'{case["id"]}/{case["seed"]}'
        if key not in cases:
            cases[key] = capture(backend, bank[case["id"]], drawn[key])
        assert len(cases[key]["options"]) == len(case["score"])
        if index % 8 == 0:
            atomic(checkpoint, dict(binding=binding, cases=cases))
            print(f"{index}/{len(source) + len(target)}", flush=True)
    assert len(cases) == len(source) + len(target) == 264
    atomic(output / "AUDIT.json", dict(binding=binding, states=len(cases), errors=0, cases=cases,
        generated_new_tokens=0, scope="Full normalized scores from verified archived drafts on the fixed "
        "model. Both caps are rescored separately. For a direct boxed answer there is no option score or readout charge."))
    checkpoint.unlink(missing_ok=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
