"""Measure how the numerical draft changes option scores on archived development states."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from mmlupro_cap384_raw_readout import check_receipt, request_budget
from mmlupro_cap512_raw_readout import CUE
from mmlupro_initial_cap_checkpoint import checked_batch, controls
from mmlupro_near_cap_readout import NAME as ARCHIVE, prefix_rows
from mmlupro_route_confirmation import REG, options
from mmlupro_v60_submitted_audit import read
from voc_baseline.grading import grade_answer
import portable_voc


NAME = "mmlupro-incremental-readout-development"
ALPHAS = (0.0,0.5,1.0)


def log_scores(backend,prompt,choices):
    """Replicate the frozen shared-cache readout, keeping all normalized option scores."""
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache, make_prompt_cache

    model = backend.model
    caches = make_prompt_cache(model)
    prefill = model.model(mx.array([prompt]),cache=caches)[0,-1]
    head = model.model.embed_tokens.as_linear if model.args.tie_word_embeddings else model.lm_head
    logits = head(prefill).astype(mx.float32)
    scores = np.asarray(logits[mx.array([option[0] for option in choices])]-mx.logsumexp(logits)).copy()
    width = max(map(len,choices))-1
    if width:
        forks = []
        for entry in caches:
            if not isinstance(entry,KVCache):
                raise TypeError("The reference uses a standard KV cache")
            key,value,length = entry.state
            fork = KVCache()
            first,second = key[:,:,:length,:],value[:,:,:length,:]
            fork.state = (mx.broadcast_to(first,(len(choices),*first.shape[1:])),
                          mx.broadcast_to(second,(len(choices),*second.shape[1:])),length)
            forks.append(fork)
        hidden = model.model(mx.array([option[:-1]+[0]*(width-len(option)+1) for option in choices]),cache=forks)
        positions = [(i,j,token) for i,option in enumerate(choices) for j,token in enumerate(option[1:])]
        indices,tokens,targets = [mx.array(field) for field in zip(*positions,strict=True)]
        next_logits = head(hidden[indices,tokens]).astype(mx.float32)
        step = next_logits[mx.arange(len(positions)),targets]-mx.logsumexp(next_logits,axis=1)
        np.add.at(scores,np.asarray(indices),np.asarray(step))
    return scores / np.array([len(option) for option in choices])


def measure(backend,short,model_problem,row,expected):
    from voc_controller.state import State

    state = State.from_dict(row["state"])
    prefix = short.complete_state_input(backend,state)
    draft = row["answer"]["token_ids"]
    cue = backend.encode(CUE)
    offers = options(model_problem.question)
    tokens = [backend.encode(value+"}") for value in offers]
    full = log_scores(backend,prefix+draft+cue,tokens)
    indices = np.argsort(-full,kind="stable")
    first,second = indices[:2]
    assert offers[first] == expected["value"] and np.isclose(full[first]-full[second],expected["margin"],atol=1e-5)
    additional_input = len(prefix)+len(cue)+len(tokens)*(max(map(len,tokens))-1)
    base = log_scores(backend,prefix+cue,tokens)
    choices = {}
    for alpha in ALPHAS:
        index = int(np.argmax(full-alpha*base))
        label = f"alpha_{alpha:g}"
        choice = offers[index]
        correct = int(grade_answer(r"\boxed{"+choice+"}",model_problem.answer,model_problem.grader).correct)
        choices[label] = dict(value=choice,correct=correct,generated=len(tokens[index]),
                              submitted=expected["submitted"]+(additional_input if alpha else 0))
    return dict(expected=expected["value"], choices=choices,
                prompt_only_scores=base.tolist(), draft_scores=full.tolist())


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc

    root = root.resolve()
    original = root / ARCHIVE
    proof_file = original / "AUDIT.json"
    proof = read(proof_file)
    existing = read(original / "manifest.json")
    assert (existing["status"],existing["states"],existing["errors"]) == ("complete",1924,0)
    assert existing["registration"] == proof["registration"]
    study = "477"
    binding, problems, seeds, records = controls(root,study)
    assert binding == proof["registration"]["sources"][study]
    token_path = portable_voc.MODEL.with_name("tokenizer.json")
    assert portable_voc.hash_file(token_path) == proof["registration"]["tokenizer"]
    tokenizer = Tokenizer.from_file(str(token_path))
    backend,q,bank = v60.gate.backend_for(REG,portable_voc.verify_inputs(REG,portable_voc.hash_file(REG)))
    assert q.sha256 == portable_voc.Q_SHA and set(bank) == set(problems)
    output = root / NAME
    output.mkdir(exist_ok=True)
    totals = defaultdict(lambda: defaultdict(Counter))
    receipts = {}
    started = perf_counter()
    for name,ids,seed,_,source,_ in records:
        key = f"{study}/{name}"
        replay = checked_batch(original / key,proof["batches"][key])
        trace_hash = sha256(json.dumps(source["rows"],sort_keys=True).encode()).hexdigest()
        assert (replay["ids"],replay["seed"],replay["source"]) == (ids,seed,trace_hash)
        answer_rows = prefix_rows(source["rows"],432,tokenizer)
        for qid,row,expected in zip(ids,answer_rows,replay["arms"]["432"]["rows"],strict=True):
            assert (row["id"],row["seed"]) == (qid,seed)
            if expected is None:
                continue
            check_receipt(expected,request_budget(row,problems[qid],tokenizer),problems[qid])
            item = measure(backend,v60.short,bank[qid],row,expected)
            assert item["choices"]["alpha_0"]["correct"] == expected["correct"]
            receipts[f"{qid}/{seed}"] = item
            for label,result in item["choices"].items():
                totals[seed][label].update(
                    states=1,correct=result["correct"],generated=result["generated"],submitted=result["submitted"],
                    corrected=int(result["correct"]>expected["correct"]),
                    regressed=int(result["correct"]<expected["correct"]))
            if len(receipts)%32 == 0:
                print(len(receipts),"measured",flush=True)
    for seed in seeds:
        assert totals[seed]["alpha_0"]["states"] == proof["by_seed"][str(seed)]["direct_432"]["requests"]
    audit = dict(created=utc(),model=portable_voc.MODEL_SHA,source_sha256=portable_voc.hash_file(proof_file),
                 runner_sha256=portable_voc.hash_file(Path(__file__)),by_seed=totals,states=len(receipts),
                 elapsed_seconds=perf_counter()-started,independent=False,
                 scope="Development experiment on the archived truncated 477-question states. It physically scores "
                       "the before- and after-draft contexts with shared-prefix scoring. Subtract the fixed fraction "
                       "of the before-draft scores. The table isolates readout token charges. It does not remeasure "
                       "draft decoding or end-to-end timing.",cases=receipts)
    path = output / "AUDIT.json"
    stage = path.with_suffix(".next")
    stage.write_text(json.dumps(audit,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    stage.replace(path)
    print(dict(totals),flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
