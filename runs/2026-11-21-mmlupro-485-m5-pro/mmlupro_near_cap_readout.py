"""Measure direct readout from 432- and 448-token prefixes on both exposed panels."""

from collections import Counter,defaultdict
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

from tokenizers import Tokenizer

from mathbench_choice_readout import load_score_module
from mmlupro_cap384_raw_readout import check_receipt,request_budget,tally
from mmlupro_cap512_raw_readout import measure
from mmlupro_initial_cap_checkpoint import controls,reconcile
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-near-cap-readout-development"
CAPS = (432,448)
REQUESTS = {103303:(105,94),103307:(116,99),102529:(236,234),102533:(245,235)}


def prefix_rows(rows,cap,tokenizer):
    prepared = []
    for row in rows:
        answer = row["answer"]
        if answer is None or len(answer["token_ids"])<=cap:
            assert answer is None or answer["finish_reason"]!="length"
            prepared.append(dict(id=row["id"],seed=row["seed"],state=row["state"],answer=answer))
            continue
        ids = answer["token_ids"][:cap]
        draft = dict(token_ids=ids,finish_reason="length",text=tokenizer.decode(ids,skip_special_tokens=True))
        prepared.append(dict(id=row["id"],seed=row["seed"],state=row["state"],answer=draft))
    return prepared


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic

    inputs = {panel:controls(root,panel) for panel in ("477","485")}
    seal = portable_voc.hash_file(REG)
    plans = {"477":portable_voc.verify_inputs(REG,seal)}
    cross = portable_voc.hash_file(portable_voc.CROSS)
    plans["485"] = portable_voc.verify_inputs(portable_voc.CROSS,cross)
    assert plans["477"]["original"]==plans["485"]["original"]
    scorer_file = portable_voc.source_path(plans["477"]["scorer_path"])
    token_path = portable_voc.MODEL.with_name("tokenizer.json")
    tokenizer = Tokenizer.from_file(str(token_path))
    protocol = dict(caps=list(CAPS),seal=seal,cross=cross,model=portable_voc.MODEL_SHA,q=portable_voc.Q_SHA,
        sources={k:v[0] for k,v in inputs.items()},scorer=portable_voc.hash_file(scorer_file),
        tokenizer=portable_voc.hash_file(token_path),runner=portable_voc.hash_file(Path(__file__)),
        measurement=portable_voc.hash_file(Path(measure.__code__.co_filename)))
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    manifest = folder/"manifest.json"
    with (folder/"worker.lock").open("a") as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        previous = read(manifest) if manifest.exists() else dict(registration=protocol,started=utc())
        assert previous["registration"]==protocol
        if previous.get("status")=="complete":
            proof = read(folder/"AUDIT.json")
            assert proof["registration"]==protocol
            assert all(portable_voc.hash_file(folder/f)==digest for f,digest in proof["batches"].items())
            return
        state = dict(registration=protocol,status="running",states=0,target=1924,
                     calls=0,errors=0,started=previous["started"])
        atomic(manifest,state)
        try:
            scorer = load_score_module(scorer_file)
            totals = defaultdict(lambda:defaultdict(Counter))
            seen,hashes = set(),{}
            for study,(_,questions,seeds,batches) in inputs.items():
                backend,q,bank = v60.gate.backend_for(REG if study=="477" else portable_voc.CROSS,plans[study])
                assert q.sha256==portable_voc.Q_SHA and bank.keys()==questions.keys()
                directory = folder/study
                directory.mkdir(exist_ok=True)
                for name,ids,seed,_,base,ref in batches:
                    assert seed in seeds
                    rows = base["rows"]
                    archive_hash = sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
                    order = list(CAPS)
                    random.Random(name+"near-cap").shuffle(order)
                    path = directory/name
                    saved = read(path) if path.exists() else dict(ids=ids,seed=seed,source=archive_hash,order=order,arms={})
                    assert (saved["ids"],saved["seed"],saved["source"],saved["order"])==(ids,seed,archive_hash,order)
                    arms = {cap:prefix_rows(rows,cap,tokenizer) for cap in CAPS}
                    for cap in order:
                        key = str(cap)
                        if key not in saved["arms"]:
                            replies,elapsed = measure(backend,v60,scorer,bank,arms[cap])
                            saved["arms"][key] = dict(rows=replies,readout_seconds=elapsed)
                            atomic(path,saved)
                        totals[seed][f"direct_{cap}"].update(component_seconds=saved["arms"][key]["readout_seconds"])
                    cost512 = reconcile(base,tokenizer)
                    for i,(qid,row,prior,cost) in enumerate(zip(ids,rows,ref["rows"],cost512,strict=True)):
                        key = qid,seed
                        assert key==(row["id"],row["seed"])==(prior["problem_id"],prior["seed"]) and key not in seen
                        seen.add(key)
                        old = prior["correct"],prior["output_tokens"],prior["input_tokens_submitted"]
                        tally(totals[seed],"original70",old,old)
                        for cap in CAPS:
                            original = arms[cap][i]
                            transaction = saved["arms"][str(cap)]["rows"][i]
                            capped = (original["answer"] or {}).get("finish_reason")=="length"
                            assert (transaction is not None)==capped
                            outcome = cost
                            if transaction is not None:
                                check_receipt(transaction,request_budget(original,questions[qid],tokenizer),questions[qid])
                                outcome = (transaction["correct"],transaction["base_out"]+transaction["generated"],
                                           transaction["base_in"]+transaction["submitted"])
                                totals[seed][f"direct_{cap}"].update(requests=1)
                                state["calls"] += 1
                            tally(totals[seed],f"direct_{cap}",outcome,old)
                    hashes[str(path.relative_to(folder))] = portable_voc.hash_file(path)
                    state.update(states=len(seen),updated=utc())
                    atomic(manifest,state)
                    print(json.dumps({k:state[k] for k in ("states","calls","errors","target")}),flush=True)
                del backend
            assert state["states"]==1924 and len(hashes)==242
            assert sum(sum(v) for v in REQUESTS.values())==state["calls"]
            for seed,requests in REQUESTS.items():
                assert tuple(totals[seed][f"direct_{cap}"]["requests"] for cap in CAPS)==requests
            atomic(folder/"AUDIT.json",dict(registration=protocol,states=1924,batches=hashes,by_seed=totals,
                scope="Exposed development cases only. Scores options directly from the archived "
                "512 draft truncated to 432 or 448; earlier natural endings use their original "
                "recorded completion. Charges the full exact input to the readout and the chosen "
                "option length. Timing covers physical readout components only. No independent "
                "evaluation or adaptive inference timing."))
            state["status"] = "complete"
        except BaseException as error:
            state.update(status="interrupted",errors=1,detail=f"{type(error).__name__}: {error}")
            raise
        finally:
            state["updated"] = utc()
            atomic(manifest,state)


if __name__=="__main__":
    run(Path(sys.argv[1]))
