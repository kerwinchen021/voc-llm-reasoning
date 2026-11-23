"""Measure archived token probabilities at the 384-token early-exit checkpoint."""

from collections import Counter,defaultdict
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from mmlupro_cap384_latent_capture import EXPECTED
from mmlupro_cap384_raw_readout import request_budget
from mmlupro_initial_cap_checkpoint import checkpoint,controls
from mmlupro_route_confirmation import REG
from mmlupro_short_confidence import positions,teacher_score
from mmlupro_short_confidence_audit import confidence_features
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-cap384-token-confidence-development"


def batch_requests(backend, short, tokenizer, questions, rows, future):
    from voc_controller.state import State

    cases = []
    for i,(row,later) in enumerate(zip(rows,future,strict=True)):
        if not checkpoint(row,later):
            continue
        prefix = short.complete_state_input(backend,State.from_dict(row["state"]))
        answer = row["answer"]["token_ids"]
        submitted,_,_,_ = request_budget(row,questions[row["id"]],tokenizer)
        assert len(prefix)==submitted-len(row["state"]["prompt"]) and len(answer)==384
        cases.append((i,prefix,answer,positions(384)))
    return cases


def valid_result(value,prompt,answer,locations,width):
    assert (value["local_positions"],value["padded"],value["submitted"],value["generated"])==(
        locations,width,len(prompt)+len(answer)-1,len(answer))
    assert len(value["digits"])==len(locations)==len(value["statistics"])
    assert np.asarray(value["statistics"]).shape==(len(locations),3)
    feature = np.asarray(confidence_features(value))
    assert feature.shape==(40,) and np.isfinite(feature).all()
    return feature


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic

    panels = {study:controls(root,study) for study in EXPECTED}
    seal = portable_voc.hash_file(REG)
    plan = portable_voc.verify_inputs(REG,seal)
    transfer = portable_voc.verify_inputs(portable_voc.CROSS,portable_voc.hash_file(portable_voc.CROSS))
    assert plan["original"]==transfer["original"]
    tok = portable_voc.MODEL.with_name("tokenizer.json")
    tokenizer = Tokenizer.from_file(str(tok))
    protocol = dict(seal=seal,model=portable_voc.MODEL_SHA,q=portable_voc.Q_SHA,
        sources={k:v[0] for k,v in panels.items()},tokenizer=portable_voc.hash_file(tok),
        runner=portable_voc.hash_file(Path(__file__)),measurement=portable_voc.hash_file(Path(teacher_score.__code__.co_filename)))
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    manifest = folder/"manifest.json"
    with (folder/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        old = read(manifest) if manifest.exists() else dict(registration=protocol,started=utc())
        assert old["registration"]==protocol
        if old.get("status")=="complete":
            saved = read(folder/"AUDIT.json")
            assert saved["registration"]==protocol
            assert all(portable_voc.hash_file(folder/f)==h for f,h in saved["batches"].items())
            return
        state = dict(registration=protocol,started=old["started"],status="running",
                     states=0,target=1924,readouts=0,errors=0)
        atomic(manifest,state)
        try:
            backend,q,_ = v60.gate.backend_for(REG,plan)
            assert q.sha256==portable_voc.Q_SHA
            counted,hashes,seen = defaultdict(Counter),{},set()
            for study,(_,questions,seeds,batches) in panels.items():
                out = folder/study
                out.mkdir(exist_ok=True)
                for name,ids,seed,short,long,_ in batches:
                    assert seed in seeds
                    for qid,row in zip(ids,short["rows"],strict=True):
                        key = qid,seed
                        assert (row["id"],row["seed"])==key and key not in seen
                        seen.add(key)
                    cases = batch_requests(backend,v60.short,tokenizer,questions,short["rows"],long["rows"])
                    anchor = sha256(json.dumps(cases,separators=(",",":")).encode()).hexdigest()
                    path = out/name
                    if not path.exists():
                        values,seconds = teacher_score(backend,cases)
                        atomic(path,dict(ids=ids,seed=seed,anchor=anchor,rows=values,seconds=seconds))
                    result = read(path)
                    assert (result["ids"],result["seed"],result["anchor"])==(ids,seed,anchor)
                    measured = result["rows"]
                    assert set(measured)=={str(i) for i,*_ in cases}
                    width = max((len(prompt)+len(answer)-1 for _,prompt,answer,_ in cases),default=0)
                    for i,prompt,answer,locations in cases:
                        value = measured[str(i)]
                        valid_result(value,prompt,answer,locations,width)
                        counted[seed].update(readouts=1,actual_submitted=width,unpadded_submitted=value["submitted"])
                    counted[seed].update(states=len(ids),seconds=result["seconds"])
                    hashes[str(path.relative_to(folder))] = portable_voc.hash_file(path)
                    state.update(states=len(seen),readouts=sum(v["readouts"] for v in counted.values()),updated=utc())
                    atomic(manifest,state)
                    print(json.dumps({k:state[k] for k in ("states","target","readouts","errors")}),flush=True)
                assert tuple(sum(counted[s][key] for s in seeds) for key in ("states","readouts"))==EXPECTED[study]
            assert state["states"]==1924 and state["readouts"]==800 and len(hashes)==242
            atomic(folder/"AUDIT.json",dict(registration=protocol,states=1924,readouts=800,batches=hashes,by_seed=counted,
                scope="Exposed development. Teacher-force only the already observed capped draft. "
                "The archived token's log probability, its signed gap to its best alternative and "
                "the leading log probability are sampled from throughout the draft and its tail. "
                "This uses a physically measured extra forward pass with padded input counted. "
                "It does not infer independent data or emit additional model tokens."))
            state["status"] = "complete"
        except BaseException as error:
            state.update(status="interrupted",errors=1,detail=f"{type(error).__name__}: {error}")
            raise
        finally:
            state["updated"] = utc()
            atomic(manifest,state)


if __name__=="__main__":
    run(Path(sys.argv[1]))
