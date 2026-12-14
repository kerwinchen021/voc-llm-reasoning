"""Recompute full blind-option scores for the paired historical 485-question panel."""

import json
from pathlib import Path
import sys

from tokenizers import Tokenizer

from mmlupro_blind_option_vectors import atomic, capture
from mmlupro_first_pass_blind_485 import NAME as RAW
from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_rank_across_legacy_panels import legacy_cases
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-legacy485-blind-option-vectors"


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60

    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    source, _, sources = legacy_cases(root, tokenizer)
    file = root / RAW / "AUDIT.json"
    archive = read(file)
    receipts = {}
    for block in archive["batches"].values():
        saved = checked_receipt(root / block["path"], block["sha256"])
        for key, draft in zip(saved["ids"], saved["rows"], strict=True):
            identity = f'{key}/{saved["seed"]}'
            assert identity not in receipts and draft is not None
            receipts[identity] = draft
    assert len(receipts) == 970
    seal = portable_voc.hash_file(portable_voc.CROSS)
    plan = portable_voc.verify_inputs(portable_voc.CROSS, seal)
    assert seal == archive["registration"]["registration"]
    backend, q, bank = v60.gate.backend_for(portable_voc.CROSS, plan)
    assert q.sha256 == portable_voc.Q_SHA and set(bank) == set(plan["ids"])
    sources[str(file.relative_to(root))] = portable_voc.hash_file(file)
    binding = dict(sources=sources, registration_sha256=seal, model_sha256=portable_voc.MODEL_SHA,
                   runner_sha256=portable_voc.hash_file(Path(__file__)),
                   capture_sha256=portable_voc.hash_file(Path(capture.__code__.co_filename)))
    output = root / NAME
    output.mkdir(exist_ok=True)
    checkpoint = output / "CHECKPOINT.json"
    if checkpoint.exists():
        old = read(checkpoint)
        assert old["binding"] == binding
        cases = old["cases"]
    else:
        cases = {}
    for i, case in enumerate(source, 1):
        id_ = case["id"]
        key = f'{id_}/{case["seed"]}'
        if key not in cases:
            cases[key] = capture(backend, bank[id_], receipts[key])
        assert len(cases[key]["options"]) == len(case["score"])
        if i % 8 == 0:
            atomic(checkpoint, dict(binding=binding, cases=cases))
            print(f"{i}/{len(source)}", flush=True)
    assert len(cases) == len(source) == 481
    atomic(output / "AUDIT.json", dict(binding=binding, states=len(cases), errors=0, cases=cases,
        generated_new_tokens=0, independent=False, scope="Legacy physical blind draft and readout receipts "
        "are checked before scoring all choices. Reproduce original selected choice and archived token charge."))
    checkpoint.unlink(missing_ok=True)
    print(json.dumps(dict(states=len(cases), errors=0)), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
