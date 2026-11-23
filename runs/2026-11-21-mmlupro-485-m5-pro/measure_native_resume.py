"""Price continuing for up to 64 tokens when the early gate displaced a sampled token."""
from dataclasses import replace
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

import portable_voc
from collect_sciq_word_reviews import bind,register,roster
from mmlupro_blind_fusion_live import readout,scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG,options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_native_entry_dispute_smoke import decide
from voc_baseline.inference import derived_seed
from voc_controller.state import State

CAP=64


def resumes(b,short,model,rows):
    selected=[e for e in rows if e["native"]["forced"]]
    requests=[]
    for e in selected:
        n=e["native"];s=n["state"]
        assert s["reasoning"][-1]==b.think_end and n["ordinary_token"]!=b.think_end
        assert n["ordinary_token"] not in b.eos_ids
        prefix=s["prompt"]+s["reasoning"][:-1]+[n["ordinary_token"]]
        requests.append((prefix,CAP-1,derived_seed(n["seed"],n["id"],"resume-native-64"),True))
    result={}
    for e,req,g in zip(selected,requests,b.generate_many(requests),strict=True):
        n=e["native"];st=State.from_dict(n["state"])
        ids=st.reasoning[:-1]+(n["ordinary_token"],)+tuple(g.token_ids)
        end=replace(st,reasoning=ids,text=b.tokenizer.decode(ids,skip_special_tokens=True),finish_reason=g.finish_reason)
        values=options(st.question)
        context=short.complete_state_input(b,end)+b.encode("\n\nFinal answer: "+r"\boxed{")
        ro=readout(b,scorer_for(b),context,[b.encode(v+"}") for v in values],values)
        i,prob=decide(model,dict(length=len(ids),readout=ro),e["entry"])
        result[n["id"]]=dict(choice=i,prob=prob,ordinary=n["ordinary_token"],suffix=g.token_ids,finish=g.finish_reason,
            prefix_submitted=len(req[0]),readout=ro,extra=1+len(g.token_ids)+ro["generated"],
            extra_total=1+len(g.token_ids)+ro["generated"]+len(req[0])+ro["submitted"])
    return result


def training_inputs(src, folder):
    for label,d,receipt in [("digit",src,src/"paired/AUDIT.json"),("word",folder/"training",folder/"training/AUDIT.json")]:
        for name,h in read(receipt)["receipts"].items():
            b=checked_batch(d/name,h)
            rows=list(b["arms"]["early"]["rows"].values()) if label=="digit" else b["rows"]
            yield label+"-"+Path(name).name,h,rows


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    folder,q,plan,model=bind(root);src=folder.parent
    out=folder/"resume64";out.mkdir(exist_ok=True)
    reg=register(out/"REGISTRATION.json",dict(runner=hash_file(Path(__file__)),original_q=q.sha256,
        digit=hash_file(src/"paired/AUDIT.json"),word=hash_file(folder/"training/AUDIT.json"),
        early_model=hash_file(root/"short-option-rotation-development/live-smoke/MODEL.json"),cap=CAP,
        rule="Training actions on the 138 SciQ source questions only. Retain all early charges, discard the forced terminator in the new prefix, insert and charge the gate's displaced ordinary token. Resubmit whole input and sample at most 63 additional tokens, new named substream, then pay for one numeric readout. Retain already purchased entry letter evidence. No resume at natural termination or original cap."))
    b=None;receipts={};states=0
    for name,h,early in training_inputs(src,folder):
        path=out/name
        if not path.exists():
            if b is None:b,_,_=v60.gate.backend_for(REG,plan)
            start=perf_counter();rows=resumes(b,v60.short,model,early);wall=perf_counter()-start
            atomic(path,dict(registration=reg,source=h,rows=rows,seconds=wall))
        got=read(path);assert got["registration"]==reg and got["source"]==h
        assert set(got["rows"])=={r["native"]["id"] for r in early if r["native"]["forced"]}
        for x in got["rows"].values():
            assert x["extra"]==1+len(x["suffix"])+x["readout"]["generated"]
            assert x["extra_total"]==x["extra"]+x["prefix_submitted"]+x["readout"]["submitted"]
        receipts[name]=hash_file(path);states+=len(got["rows"])
    atomic(out/"AUDIT.json",dict(training_only=True,registration=reg,receipts=receipts,resumed=states,question_seeds=276))
    print("physical training resumes",states,"/ 276",flush=True)


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root)
