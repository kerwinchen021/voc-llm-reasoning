"""Recover all paid option scores on the archived 485-question development traces."""

from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from mmlupro_cap384_raw_readout import check_receipt, request_budget
from mmlupro_cap512_raw_readout import CUE
from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_incremental_readout_development import log_scores
from mmlupro_initial_cap_checkpoint import controls
from mmlupro_near_cap_readout import NAME as NEAR, prefix_rows
from mmlupro_route_confirmation import REG, options
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-legacy485-readout-vectors"


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from voc_controller.state import State

    root = root.resolve()
    source,questions,seeds,batches = controls(root,"485")
    archive = root/NEAR
    ref = archive/"AUDIT.json"
    evidence = read(ref)
    assert evidence["registration"]["sources"]["485"]==source
    assert read(archive/"manifest.json")["status"]=="complete"
    tokenizer_path = portable_voc.MODEL.with_name("tokenizer.json")
    assert portable_voc.hash_file(tokenizer_path)==evidence["registration"]["tokenizer"]
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    plan = portable_voc.verify_inputs(REG,portable_voc.hash_file(REG))
    backend,q,_ = v60.gate.backend_for(REG,plan)
    assert q.sha256==portable_voc.Q_SHA
    cue = backend.encode(CUE)
    records = {}
    start = perf_counter()
    for name,ids,seed,_,data,_ in batches:
        asset = f"485/{name}"
        receipt = checked_receipt(archive/asset,evidence["batches"][asset])
        digest = sha256(json.dumps(data["rows"],sort_keys=True).encode()).hexdigest()
        assert (receipt["ids"],receipt["seed"],receipt["source"])==(ids,seed,digest)
        for key,row,paid in zip(ids,prefix_rows(data["rows"],432,tokenizer),
                                receipt["arms"]["432"]["rows"],strict=True):
            if paid is None:
                continue
            question = questions[key]
            check_receipt(paid,request_budget(row,question,tokenizer),question)
            prior = State.from_dict(row["state"])
            prefix = v60.short.complete_state_input(backend,prior)
            draft = row["answer"]["token_ids"]
            choices = options(question["question"])
            encoded = [backend.encode(value+"}") for value in choices]
            score = log_scores(backend,prefix+draft+cue,encoded)
            first,second = np.argsort(-score,kind="stable")[:2]
            assert choices[first]==paid["value"] and np.isclose(score[first]-score[second],paid["margin"],atol=1e-5)
            assert len(encoded[first])==paid["generated"]
            label = f"{key}/{seed}"
            assert label not in records
            records[label] = dict(draft_scores=score.tolist(),expected=paid["value"])
            if len(records)%64==0:
                print(len(records),"matched",flush=True)
    assert len(records)==sum(evidence["by_seed"][str(seed)]["direct_432"]["requests"] for seed in seeds)
    audit = dict(source_sha256=portable_voc.hash_file(ref),source_development="485",
        runner_sha256=portable_voc.hash_file(Path(__file__)),device="Metal",states=len(records),
        elapsed_readout_seconds=perf_counter()-start,independent=False,cases=records,
        scope="Recomputed archived 432-token readout vectors with the same Qwen3-0.6B model and tokenizer. "
              "There is no new text generation. Each readout winner, margin and emitted charge is checked "
              "against the old physical receipt. Development material only.")
    output = root/NAME
    output.mkdir(exist_ok=True)
    path = output/"AUDIT.json"
    next_ = path.with_suffix(".next")
    next_.write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n")
    next_.replace(path)
    print(len(records),"exact legacy option vectors",flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
