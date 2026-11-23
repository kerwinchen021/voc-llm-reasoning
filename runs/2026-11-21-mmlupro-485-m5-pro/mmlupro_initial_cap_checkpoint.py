"""Replay the 384-token checkpoint against paid, paired 384/512 controls."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from mathbench_transfer_fit import features
from mmlupro_budget_frontier_routing import native_state, reconcile
from mmlupro_cap512_transfer_panel import NAME as TRANSFER
from mmlupro_draft_action_audit import draft_features, stage_replay
from mmlupro_route_confirmation import REG, SEEDS, options
from mmlupro_v60_submitted_audit import read
import portable_voc
from voc_baseline.grading import numeric_value


FRONTIER = "mmlupro-budget-frontier-live"
FIXED_384 = "mmlupro-477-full-batch-development"
REFERENCE = "mmlupro-477-route-confirmation"
NAME = "mmlupro-initial-cap-checkpoint"
LABELS = ("continue_to_512", "stop_at_384")


def checkpoint(short, long):
    assert native_state(short)==native_state(long)
    before,after = short["answer"],long["answer"]
    assert (before is None)==(after is None)
    if before is None:
        return False
    ids = before["token_ids"]
    assert len(ids)<=384 and after["token_ids"][:len(ids)]==ids
    if before["finish_reason"]=="length":
        assert len(ids)==384
        return True
    assert before["finish_reason"]==after["finish_reason"] and after["token_ids"]==ids
    return False


def checked_batch(path,digest):
    assert portable_voc.hash_file(path)==digest
    return read(path)


def controls(root, study):
    if study=="477":
        files = [root/tag/"AUDIT.json" for tag in (FRONTIER,FIXED_384,REFERENCE)]
        sweep,earlier,original = map(read,files)
        assert sweep["registration"]["source"]==portable_voc.hash_file(files[1])
        assert sweep["registration"]["reference"]==portable_voc.hash_file(files[2])
        assert sweep["states"]==954 and len(sweep["batches"])==120

        def paired():
            for name,digest in sorted(sweep["batches"].items()):
                long = checked_batch(root/FRONTIER/"batches"/name,digest)
                short = checked_batch(root/FIXED_384/"batches"/name,earlier["batch_hashes"][name])
                old = checked_batch(root/REFERENCE/"batches"/name,original["verified_batches"][name])
                assert (long["ids"],long["seed"])==(short["ids"],short["seed"])==(old["ids"],old["seed"])
                yield name,long["ids"],long["seed"],short,long["arms"]["512"],old["arms"]["original70"]

        cohort = REG.with_name("cohort477.jsonl")
        seeds = SEEDS
    else:
        assert study=="485"
        folder = root/TRANSFER
        files = [folder/"ACQUISITION.json",folder/"manifest.json",root/"AUDIT_BY_SEED.json"]
        sweep,status,original = map(read,files)
        assert (status["status"],status["states"],status["errors"])==("complete",970,0)
        assert sweep["registration"]==status["registration"] and len(sweep["batches"])==122
        assert portable_voc.hash_file(files[2])==sweep["registration"]["prior_exposure"]
        cross = portable_voc.verify_inputs(portable_voc.CROSS,sweep["registration"]["cross_registration"])
        archived = {Path(path).name:(path,h) for path,h in original["batch_sha256"].items()}
        assert archived.keys()==sweep["batches"].keys()

        def paired():
            for name,digest in sorted(sweep["batches"].items()):
                b = checked_batch(folder/"batches"/name,digest)
                path,h = archived[name]
                old = checked_batch(root/path,h)
                assert (b["ids"],b["seed"])==(old["ids"],old["seed"])
                yield name,b["ids"],b["seed"],b["short_cap"],b["base"],old["arms"]["original70"]

        cohort = portable_voc.CROSS.with_name("cohort485.jsonl")
        seeds = tuple(cross["seeds"])
    sources = {str(path.relative_to(root)):portable_voc.hash_file(path) for path in files}
    questions = {r["id"]:r for r in map(json.loads,cohort.read_text().splitlines())}
    return sources,questions,seeds,paired()


def run(root, study):
    started = perf_counter()
    sources,questions,study_seeds,batches = controls(root,study)
    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    seen = {}
    matrix,baseline,legal,folds,seeds = [],[],[],[],[]
    with_stem,with_draft = [],[]
    transitions = defaultdict(lambda:defaultdict(Counter))
    for name,ids,seed,short,long,old in batches:
        fold = sha256(("draft-action-v1|"+name.split("-",1)[0]).encode()).digest()[0]%5
        assert seed in study_seeds
        short_cost,long_cost = (reconcile(arm,tokenizer) for arm in (short,long))
        assert sum(r["output_tokens"] for r in old["rows"])==old["generated"]
        assert sum(r["input_tokens_submitted"] for r in old["rows"])==old["submitted"]
        for q,a,b,control,low,high in zip(ids,short["rows"],long["rows"],old["rows"],short_cost,long_cost,strict=True):
            key = (q,seed)
            assert key==(a["id"],a["seed"])==(b["id"],b["seed"])==(control["problem_id"],control["seed"])
            assert key not in seen
            seen[key] = fold
            eligible = checkpoint(a,b)
            if not eligible:
                assert low==high and a["accepted"]==b["accepted"]
            row = questions[q]
            stem = features(row)
            values = [float(numeric_value(x)) for x in options(row["question"])]
            with_stem.append(stem)
            with_draft.append(np.r_[stem,draft_features({"answer":a["answer"]},values)])
            matrix.append((high,low))
            legal.append((True,eligible))
            folds.append(fold)
            seeds.append(seed)
            baseline.append((control["correct"],control["output_tokens"],
                             control["input_tokens_submitted"]+control["output_tokens"]))
            group = "at_384_limit" if eligible else "ended_before_cap"
            transitions[seed][group].update(n=1,correct_384=low[0],correct_512=high[0],
                corrected_at_512=int(high[0]>low[0]),spoiled_at_512=int(high[0]<low[0]),
                generated_delta_512=high[1]-low[1],total_delta_512=sum(high[1:])-sum(low[1:]))
    expected = int(study)
    assert len(questions)==expected and set(seen)=={(qid,s) for qid in questions for s in study_seeds}
    assert all(len({seen[q,s] for s in study_seeds})==1 for q in questions)
    result = stage_replay(LABELS,{"checkpoint_stem_features":np.array(with_stem),
                                 "checkpoint_draft_features":np.array(with_draft)},
        *np.array(matrix).transpose(2,0,1),np.array(legal),np.array(baseline),np.array(folds),np.array(seeds),
        study_seeds=study_seeds)
    folder = root/f"{NAME}-{study}-development"
    folder.mkdir(exist_ok=True)
    pending = folder/"AUDIT.next"
    pending.write_text(json.dumps(dict(states=len(seen),sources=sources,paired_effects=transitions,results=result,
        runner_sha256=portable_voc.hash_file(Path(__file__)),
        evaluator_sha256=portable_voc.hash_file(Path(stage_replay.__code__.co_filename)),
        seconds=perf_counter()-started,
        scope="Replay of physical fixed-cap controls on exposed questions. The gate opens only at a "
        "matched 384-token draft, before any recovery or final readout. Earlier completions reconcile "
        "across the two controls. Both seeds share folds by batch. Costs include the complete measured "
        "downstream policy, with no second prefill charged for taking the continuous longer decode. "
        "Adaptive elapsed time and independent confirmation are unmeasured."),indent=2)+"\n")
    pending.replace(folder/"AUDIT.json")
    print(json.dumps({name:{seed:[r["correct"],r["generated_saving_pct"],r["total_saving_pct"]]
                           for seed,r in trial["by_seed"].items()}
                      for name,trial in result["nested"].items()},indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]),sys.argv[2])
