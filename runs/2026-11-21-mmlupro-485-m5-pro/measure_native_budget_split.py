"""At equal maximum budgets, move 64 tokens from initial reasoning to the native answer."""
from collections import Counter
import fcntl
from pathlib import Path
import re
import sys
from time import perf_counter

import portable_voc
from audit_option_trajectory import NUMBER, parsed
from collect_sciq_word_reviews import bind, register
from fit_range_original_pairs import ROOT
from measure_capped_original_tail import source
from mmlupro_blind_fusion_live import readout, scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG,options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from voc_baseline.grading import grade_answer,extract_answer
from voc_baseline.inference import Generation, derived_seed

CUE="\n\nFinal answer: "+r"\boxed{"
EXPLICIT=re.compile(r"(?:final\s+answer|answer|requested\s+(?:value|number))\s*(?:(?:is|equals|should be|would be)\s*)?[:=]?\s*$",re.I)


def committed(text,vals,mode):
    value=extract_answer(text)
    if value is not None and r"\boxed{" in text and parsed(value) in vals:return vals.index(parsed(value)),False
    if mode=="box":return None
    plain=text.replace("**","").replace("$","")
    for m in NUMBER.finditer(plain):
        # A following delimiter establishes the number is complete. Do not accept a decimal point mid-value.
        if m.end()==len(plain) or plain[m.end():] in (".",",","/","e","E"):continue
        value=parsed(m.group())
        if value in vals and EXPLICIT.search(plain[max(0,m.start()-60):m.start()]):return vals.index(value),True
    return None


def first_commit(b,tokens,vals,mode):
    choices=list(map(parsed,vals))
    for end in range(1,len(tokens)+1):
        result=committed(b.tokenizer.decode(tokens[:end],skip_special_tokens=True),choices,mode)
        if result is not None:
            i,emit=result;return dict(at=end,choice=i,emit=len(b.encode(r"\boxed{"+vals[i]+"}")) if emit else 0)
    return None


def convert(b,question,initial,ctx,full,cap,details):
    kept=full.token_ids[:cap];text=b.tokenizer.decode(kept,skip_special_tokens=True)
    gen=len(initial)+len(kept);sub=details["prompt"]+len(ctx);vals=options(question)
    explicit=extract_answer(text) is not None and r"\boxed{" in text
    ro=None
    if not explicit and not (full.finish_reason=="eos" and len(full.token_ids)<=cap):
        ro=readout(b,scorer_for(b),ctx+kept+b.encode(CUE),[b.encode(v+"}") for v in vals],vals)
        text=r"\boxed{"+vals[ro["choice"]]+"}";gen+=ro["generated"];sub+=ro["submitted"]
    return dict(text=text,gen=gen,total=sub+gen,readout=ro,early=False)


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _,q,plan,_=bind(root);questions,refs=source(root)
    parent=root/ROOT/"range-training-mixed/original-pairs/stratified/capped-tail";out=parent/"budget-split";out.mkdir(exist_ok=True)
    audit=read(parent/"AUDIT.json")
    seal=register(out/"REGISTRATION.json",dict(runner=hash_file(Path(__file__)),q=q.sha256,source=hash_file(parent/"AUDIT.json"),
        arm_pairs=[["64.160","128.96"],["64.224","128.160"]],seeds=[103303,103307],initial_seed="checkpoint",answer_seed="capped-native-answer",
        scope="Same question, native prefix, and final-answer sampling seed. Compare two reallocations at equal maximum initial+answer tokens (224 and 288), including EOS and any paid terminal readout. Evaluate first complete offered boxed answer and first explicit answer statement as secondary causal stopping rules. Explicit numeric surface without a box pays an additional canonical emission. Use source training data only; post-hoc true outcomes never decide when to stop."))
    b=None;receipts={};matrix={};totals={}
    for name,(file,h,field) in refs.items():
        original=checked_batch(file,h);cs=(original["arms"]["original"] if field=="arms" else original["arm"])["rows"]
        prior=checked_batch(parent/name,audit["receipts"][name])
        dest=out/name
        if not dest.exists():
            if b is None:b,_,_=v60.gate.backend_for(REG,plan)
            tick=perf_counter();reqs=[];contexts=[]
            for c in cs:
                k=c["problem_id"];st=c["original_state"];tokens=st["reasoning"][:64]
                why="think_end" if tokens and tokens[-1]==b.think_end else "length"
                ctx=st["prompt"]+tokens+b.finalization_suffix(Generation([],"",why,0))
                contexts.append(ctx);reqs.append((ctx,224,derived_seed(c["seed"],k,"capped-native-answer"),False))
            stream=b.generate_many(reqs);data={}
            for c,ctx,d in zip(cs,contexts,stream,strict=True):
                k=c["problem_id"];question=questions[k]["question"];st=c["original_state"];vals=options(question)
                piece=dict(prompt=len(st["prompt"]),ctx=len(ctx),ids=d.token_ids,finish=d.finish_reason,variants={})
                for width,ids,base in [(64,d.token_ids,None),(128,prior["rows"][k]["initial128"]["ids"],prior["rows"][k]["initial128"])]:
                    found={m:first_commit(b,ids,vals,m) for m in ("box","explicit")}
                    piece[str(width)+"_commit"]=found
                    for cap in ((160,224) if width==64 else (96,160)):
                        if base:
                            v=base["results"][str(cap)];normal=dict(text=v["text"],gen=v["gen"],total=v["total"],readout=v["readout"],early=False)
                        else:normal=convert(b,question,st["reasoning"][:64],ctx,d,cap,piece)
                        key=f"{width}.{cap}";piece["variants"][key]=normal
                        for mode,check in found.items():
                            if check and check["at"]<=cap:
                                ng=min(width,len(st["reasoning"]))+check["at"]+check["emit"]
                                ns=len(st["prompt"])+(base["final_prompt"] if base else len(ctx))
                                alt=dict(text=r"\boxed{"+vals[check["choice"]]+"}",gen=ng,total=ng+ns,early=True)
                            else:alt=normal
                            piece["variants"][key+"."+mode]=alt
                data[k]=piece
            atomic(dest,dict(registration=seal,rows=data,seconds=perf_counter()-tick))
        z=read(dest);assert z["registration"]==seal;receipts[name]=hash_file(dest)
        for c in cs:
            k=c["problem_id"];s=str(c["seed"]);ques=questions[k];row={}
            for key,v in z["rows"][k]["variants"].items():
                hit=int(grade_answer(v["text"],ques["answer"],ques["grader"]).correct);row[key]=[hit,v["gen"],v["total"]]
                m=totals.setdefault(key,{}).setdefault(s,Counter());m.update(n=1,correct=hit,gen=v["gen"],total=v["total"],early=int(v["early"]))
            matrix.setdefault(k,{})[s]=row
        print(name,flush=True)
    assert len(matrix)==47 and all(len(s)==2 for s in matrix.values())
    atomic(out/"AUDIT.json",dict(independent=False,training_only=True,registration=seal,receipts=receipts,by_seed=totals,matrix=matrix))
    print({k:v for k,v in totals.items() if len(k.split("."))==2})
if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root)
