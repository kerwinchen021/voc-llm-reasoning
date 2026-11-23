"""Capture frozen-model representations from existing capped development drafts."""

from collections import Counter,defaultdict
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from mmlupro_cap384_raw_readout import request_budget
from mmlupro_initial_cap_checkpoint import checkpoint,controls
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-cap384-latent-capture-development"
EXPECTED = {"477":(954,273),"485":(970,527)}


def capture(backend, prompts):
    import mlx.core as mx

    if not prompts:
        return np.empty((0,0),dtype=np.float32),np.empty((0,0),dtype=np.float32),0.
    lengths = list(map(len,prompts))
    width = max(lengths)
    assert min(lengths)>=384 and width<=backend.context_limit
    began = perf_counter()
    ids = mx.array([p+[0]*(width-len(p)) for p in prompts])
    hidden = backend.model.model(ids).astype(mx.float32)
    end = mx.array(lengths)
    position = mx.arange(width)[None,:]
    valid = (position>=end[:,None]-64)&(position<end[:,None])
    tail = (hidden*valid[:,:,None]).sum(axis=1)/64.
    edge = hidden[mx.arange(len(prompts)),end-1]
    endpoint,center = np.asarray(edge),np.asarray(tail)
    return endpoint,center,perf_counter()-began


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic
    from voc_controller.state import State

    folder = root/NAME
    folder.mkdir(exist_ok=True)
    study_inputs = {cohort:controls(root,cohort) for cohort in EXPECTED}
    seal = portable_voc.hash_file(REG)
    plan = portable_voc.verify_inputs(REG,seal)
    cross = portable_voc.hash_file(portable_voc.CROSS)
    check = portable_voc.verify_inputs(portable_voc.CROSS,cross)
    assert plan["original"]==check["original"]
    tokenizer_path = portable_voc.MODEL.with_name("tokenizer.json")
    tok = Tokenizer.from_file(str(tokenizer_path))
    protocol = dict(registration=seal,cross_registration=cross,model=portable_voc.MODEL_SHA,q=portable_voc.Q_SHA,
        tokenizer=portable_voc.hash_file(tokenizer_path),runner=portable_voc.hash_file(Path(__file__)),
        expected=EXPECTED,sources={key:p[0] for key,p in study_inputs.items()})
    protocol = json.loads(json.dumps(protocol))
    manifest = folder/"manifest.json"
    with (folder/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prior = read(manifest) if manifest.exists() else dict(registration=protocol,started=utc())
        assert prior["registration"]==protocol
        if prior.get("status")=="complete":
            proof = read(folder/"AUDIT.json")
            assert proof["registration"]==protocol
            assert all(portable_voc.hash_file(folder/f)==h for f,h in proof["batches"].items())
            return
        state = dict(registration=protocol,status="running",states=0,target=1924,captures=0,errors=0,
                     started=prior["started"])
        atomic(manifest,state)
        try:
            backend,q,_ = v60.gate.backend_for(REG,plan)
            assert q.sha256==portable_voc.Q_SHA
            seen,hashes,amount = set(),{},defaultdict(Counter)
            for study,(_,questions,seeds,batches) in study_inputs.items():
                store = folder/study
                store.mkdir(exist_ok=True)
                visited = 0
                for name,ids,seed,short,long,_ in batches:
                    assert seed in seeds
                    capture_ids,prompts,batch_positions = [],[],[]
                    for i,(qid,row,later) in enumerate(zip(ids,short["rows"],long["rows"],strict=True)):
                        key = qid,seed
                        assert key==(row["id"],row["seed"])==(later["id"],later["seed"])
                        assert key not in seen
                        seen.add(key)
                        if not checkpoint(row,later):
                            continue
                        answer = row["answer"]["token_ids"]
                        raw = v60.short.complete_state_input(backend,State.from_dict(row["state"]))+answer
                        base,_,_,_ = request_budget(row,questions[qid],tok)
                        assert len(raw)==base-len(row["state"]["prompt"])+384
                        capture_ids.append(qid)
                        batch_positions.append(i)
                        prompts.append(raw)
                    lengths = list(map(len,prompts))
                    padded = [max(lengths)]*len(lengths) if lengths else []
                    anchor = sha256(json.dumps(prompts,separators=(",",":")).encode()).hexdigest()
                    path = store/(Path(name).stem+".npz")
                    if not path.exists():
                        endpoint,tail,seconds = capture(backend,prompts)
                        staged = path.with_suffix(".next")
                        with staged.open("wb") as f:
                            np.savez_compressed(f,ids=capture_ids,seed=seed,positions=batch_positions,
                                original_ids=ids,anchor=anchor,lengths=lengths,padded=padded,
                                endpoint=endpoint,tail=tail,seconds=seconds)
                        staged.replace(path)
                    with np.load(path,allow_pickle=False) as saved:
                        assert (saved["ids"].tolist(),int(saved["seed"]),saved["original_ids"].tolist())==(capture_ids,seed,ids)
                        assert (saved["positions"].tolist(),str(saved["anchor"]))==(batch_positions,anchor)
                        assert saved["lengths"].tolist()==lengths and saved["padded"].tolist()==padded
                        edge,tail = saved["endpoint"],saved["tail"]
                        assert edge.shape==tail.shape and len(edge)==len(prompts)
                        assert np.isfinite(edge).all() and np.isfinite(tail).all()
                        amount[seed].update(states=len(ids),captured=len(prompts),actual_submitted=sum(padded),
                            unpadded_context=sum(lengths),seconds=float(saved["seconds"]))
                    hashes[str(path.relative_to(folder))] = portable_voc.hash_file(path)
                    visited += len(ids)
                    state.update(states=len(seen),captures=sum(a["captured"] for a in amount.values()),updated=utc())
                    atomic(manifest,state)
                    print(json.dumps({key:state[key] for key in ("states","target","captures","errors")}),flush=True)
                assert (visited,sum(amount[s]["captured"] for s in seeds))==EXPECTED[study]
            assert state["states"]==1924 and state["captures"]==800 and len(hashes)==242
            atomic(folder/"AUDIT.json",dict(registration=protocol,batches=hashes,by_seed=amount,states=1924,captures=800,
                scope="Exposed development drafts only. An extra physical forward pass reads the exact "
                "available 384-token draft context. Endpoint and the mean of the final 64 draft "
                "positions are saved. Actual submitted tokens include right padding. No generated "
                "tokens, knowledge of the answer, policy learning, or independent inference."))
            state["status"] = "complete"
        except BaseException as error:
            state.update(status="interrupted",errors=1,detail=f"{type(error).__name__}: {error}")
            raise
        finally:
            state["updated"] = utc()
            atomic(manifest,state)


if __name__=="__main__":
    run(Path(sys.argv[1]))
