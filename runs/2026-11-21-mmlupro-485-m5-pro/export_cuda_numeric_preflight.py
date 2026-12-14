"""Export verified reference requests for porting the numeric readout to CUDA."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from tokenizers import Tokenizer

from mmlupro_cap384_raw_readout import check_receipt, request_budget
from mmlupro_cap512_raw_readout import CUE
from mmlupro_initial_cap_checkpoint import checked_batch, controls
from mmlupro_near_cap_readout import NAME as SOURCE, prefix_rows
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
import portable_voc


def export(root):
    portable_voc.bridge()
    directory = root / SOURCE
    evidence = directory / "AUDIT.json"
    proof = read(evidence)
    state = read(directory / "manifest.json")
    assert (state["status"],state["states"],state["errors"]) == ("complete",1924,0)
    assert state["registration"] == proof["registration"]
    token_path = portable_voc.MODEL.with_name("tokenizer.json")
    checksum = portable_voc.hash_file(token_path)
    assert checksum == proof["registration"]["tokenizer"]
    tokenizer = Tokenizer.from_file(str(token_path))

    def encode(text):
        return tokenizer.encode(text,add_special_tokens=False).ids

    source, problems, seeds, batches = controls(root,"477")
    assert source == proof["registration"]["sources"]["477"]
    cases = defaultdict(list)
    for name,ids,seed,_,trace,_ in batches:
        record = f"477/{name}"
        saved = checked_batch(directory / record,proof["batches"][record])
        trace_digest = sha256(json.dumps(trace["rows"],sort_keys=True).encode()).hexdigest()
        assert (saved["ids"],saved["seed"],saved["source"]) == (ids,seed,trace_digest)
        earlier = prefix_rows(trace["rows"],432,tokenizer)
        paid = saved["arms"]["432"]["rows"]
        for key,row,outcome in zip(ids,earlier,paid,strict=True):
            if outcome is None:
                continue
            assert (row["seed"],row["id"]) == (seed,key)
            check_receipt(outcome,request_budget(row,problems[key],tokenizer),problems[key])
            history = row["state"]
            suffix = "\n\n" if history["finish_reason"] == "think_end" else "\n</think>\n\n"
            prompt = list(history["prompt"])+list(history["reasoning"])+encode(suffix)
            prompt += row["answer"]["token_ids"]+encode(CUE)
            values = options(problems[key]["question"])
            choices = [encode(value+"}") for value in values]
            width = max(map(len,choices))
            assert len(prompt)+len(choices)*(width-1) == outcome["submitted"]
            assert len(choices[values.index(outcome["value"])]) == outcome["generated"]
            identity = sha256(f"numeric-cuda-check|{key}|{seed}".encode()).hexdigest()
            cases[seed].append(dict(id=identity,prompt_ids=prompt,option_ids=choices,options=values,
                expected_value=outcome["value"], expected_margin=outcome["margin"],
                expected_submitted=outcome["submitted"], expected_generated=outcome["generated"],
                source_batch_sha256=proof["batches"][record], paid=0))
    selected = []
    for seed in seeds:
        low, high = sorted(cases[seed],key=lambda row: row["expected_margin"])[:4], sorted(
            cases[seed],key=lambda row: row["expected_margin"],reverse=True)[:4]
        selected.extend(low+high)
    assert len({row["id"] for row in selected}) == len(selected) == len(seeds)*8
    artifact = dict(model=portable_voc.REPO,revision=portable_voc.REVISION,weight_sha256=portable_voc.MODEL_SHA,
                    dtype="float16",tokenizer_sha256=checksum,source_sha256=portable_voc.hash_file(evidence),
                    exporter_sha256=portable_voc.hash_file(Path(__file__)), model_run=False, requests=selected,
                    scope="Development-only Metal reference cases. New CUDA execution must record option ranking, "
                          "normalized margins, and actual prefill and chosen-output token charges. This export "
                          "does not execute CUDA or establish that CUDA and Metal produce the same result.")
    folder = root / "cuda-numeric-readout-preflight"
    folder.mkdir(exist_ok=True)
    path = folder / "FIXTURES.json"
    pending = path.with_suffix(".next")
    pending.write_text(json.dumps(artifact,ensure_ascii=False,indent=2)+"\n")
    pending.replace(path)
    print(f"{len(selected)} exact reference request receipts verified and exported")


if __name__ == "__main__":
    export(Path(sys.argv[1]).resolve())
