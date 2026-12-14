"""Learn when to extend a shared 64-token reasoning prefix before finalizing."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
from hashlib import file_digest, sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
import json
from pathlib import Path
import random
from time import perf_counter, time

import numpy as np

from stochastic_voc import short_path as short
from stochastic_voc.adapter import FrozenQAdapter
from stochastic_voc.budget_online import check_deadline, utc
from stochastic_voc.data import digest, write
from stochastic_voc.matched_randomness_online import BATCH
from stochastic_voc.online import append
from stochastic_voc.verify_budgeted_online import checkpoint
from stochastic_voc.verify_distill_online import valid
from stochastic_voc.verify_gate_bridge import verify_inputs
from stochastic_voc.verify_gate_fit import ridge, standardize
from stochastic_voc.verify_grounded_answer import check_grounded
from stochastic_voc.verify_tail_online import original_pass, restart_payload
from voc_baseline.data import load_problems
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import read_jsonl, settings
from voc_controller.state import State, features, verification


JOB = "continuation-gate-v21"
ROOT = Path("research/stochastic_voc") / JOB
ARCHIVE = Path("outputs/stochastic-bounded-short-repair-v20-asdiv80-metal")
PREVIOUS = short.ROOT/"asdiv80"/"REGISTRATION.json"
DEV_DATA = ROOT/"development.jsonl"
EVAL_SLATE = ROOT.with_name(JOB+"-slate")
FROZEN = ROOT/"FROZEN.json"
ARMS = ("stop64","continue32","continue64")
STEPS = {"stop64":0,"continue32":32,"continue64":64}
DEV_SEEDS = short.CONFIRM_SEEDS
TEST_SEEDS = (99523,99529)
ALPHAS = (8.,32.,128.)
PRICES = (.04,.08,.16,.32,.64)
FLOORS = (0.,.02,.04,.06)


def register(development):
    parent=ROOT/("development" if development else "asdiv192")
    source=DEV_DATA if development else EVAL_SLATE/"cohort192.jsonl"
    seeds=DEV_SEEDS if development else TEST_SEEDS
    ids=[r["id"] for r in read_jsonl(source)]
    assert len(ids)==(128 if development else 192) and len(set(ids))==len(ids)
    if not development:
        assert not set(ids)&{r["id"] for r in read_jsonl(DEV_DATA)}
        assert set(ids)==set(json.loads((EVAL_SLATE/"EXPOSURE_AUDIT.json").read_text())["ids"])
    old=verify_inputs(PREVIOUS,digest(PREVIOUS))
    parent.mkdir(exist_ok=False)
    config=json.loads(PREVIOUS.with_name("run.json").read_text())
    config.update(name=JOB,seeds=list(seeds))
    local=parent/"cohort.jsonl"
    local.write_bytes(source.read_bytes())
    config["data"]["path"]=local.name
    write(parent/"run.json",config)
    spec=json.loads(PREVIOUS.with_name("controller.json").read_text())
    write(parent/"controller.json",spec)
    paths={p for p in old["sha256"] if p.endswith(".py")}
    paths.update(map(str,(source,local,parent/"run.json",parent/"controller.json",
                         PREVIOUS,Path(old["original"]["path"]),Path(__file__).resolve().relative_to(Path.cwd()))))
    if development:
        paths.update(map(str,(ARCHIVE/"AUDIT.json",ARCHIVE/"batches.jsonl",ARCHIVE/"manifest.json")))
    else:
        paths.update(map(str,(FROZEN,EVAL_SLATE/"EXPOSURE_AUDIT.json",
                              ROOT/"development"/"REGISTRATION.json")))
    write(parent/"REGISTRATION.json",dict(job=JOB,created=utc(),development=development,
        ids=ids,seeds=seeds,original=old["original"],prefix_cap=64,steps=STEPS,
        arms=["original70",*ARMS] if development else ["original70","stop64","gated"],
        selection="Group folds by question. Fit action-specific accuracy gains and full token forecasts. "
                  "Screen prices and gain floors on out-of-fold action values. Select the best measured "
                  "development accuracy under half of Original70's output cost where possible.",
        confirm80_sealed=True,weight_update=False,
        sha256={p:digest(p) for p in sorted(paths)}))


def backend_for(reg, plan):
    spec=spec_from_file_location("p16_short_stop",short.LOCAL)
    module=module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg,_=settings(reg.with_name("controller.json"))
    b=module.EarlyStopBackend(cfg.sampling)
    with (module.base.ROOT/"model.safetensors").open("rb") as f:
        assert file_digest(f,"sha256").hexdigest()==module.base.WEIGHT_SHA256
    old=plan["original"]
    router=FrozenQAdapter(old["path"],expected_sha256=old["sha256"])
    model=router.artifact["collection_manifest"]["model"]
    assert all(b.metadata[k]==model[k] for k in ("model_id","resolved_revision","chat_template_sha256","dtype"))
    return b,router,{p.id:p for p in load_problems(cfg.data)[0]}


def extend(backend, batch, states, steps):
    result=list(states)
    need=[i for i,(s,n) in enumerate(zip(states,steps,strict=True)) if n and s.finish_reason=="length"]
    requests=[(list(states[i].prompt+states[i].reasoning),steps[i],
               derived_seed(batch[i][1],batch[i][0].id,JOB+"-continue"),True) for i in need]
    for i,g in zip(need,backend.generate_many(requests),strict=True):
        old=states[i]
        token_ids=tuple(old.reasoning)+tuple(g.token_ids)
        result[i]=replace(old,reasoning=token_ids,text=backend.tokenizer.decode(list(token_ids),skip_special_tokens=True),
                          finish_reason=g.finish_reason,prefix_s=old.prefix_s+g.elapsed_s)
    return result


def finalizations(backend, router, pairs, states):
    """Execute the frozen v58 stopping and repair rule from supplied native states."""
    sampling=replace(backend.sampling,temperature=short.NATIVE_TEMPERATURE)
    ids=[i for i,s in enumerate(states) if s.finish_reason!="eos"]
    prompts={i:short.complete_state_input(backend,states[i]) for i in ids}
    seeds=[derived_seed(seed,p.id,short.finalize.JOB+"-"+short.p13.JOB+"-v19-answer") for p,seed in pairs]
    replies=dict(zip(ids,backend.generate_to_box(
        [(prompts[i],384,seeds[i],sampling) for i in ids]),strict=True))
    rows=[]
    for i,((p,seed),s) in enumerate(zip(pairs,states,strict=True)):
        answer=replies.get(i)
        text=answer.text if answer else s.text
        proof=check_grounded(p.question,text)
        chosen=proof["text"] if proof else short.complete_box(text) or text
        rows.append(dict(problem_id=p.id,seed=seed,route="verify" if proof else "stop",
            state=s.to_dict(),answer=asdict(answer) if answer else None,proof=proof,accepted=chosen,
            repair=None,restart=None,fallback=None,
            ledger=dict(prefix=len(s.reasoning),answer=len(answer.token_ids) if answer else 0,
                        repair=0,restart=0,fallback=0)))
    repair=[i for i in ids if not valid(rows[i]["accepted"])]
    lead=r"\boxed{"
    nudge=backend.encode("\n\nFinal numerical answer: "+lead)
    requests=[]
    for i in repair:
        p,seed=pairs[i]
        g=replies[i]
        previous=list(g.token_ids[:-1] if g.finish_reason=="eos" else g.token_ids)
        requests.append((prompts[i]+previous+nudge,64,derived_seed(seed,p.id,short.JOB+"-repair"),sampling))
    for i,g in zip(repair,backend.generate_to_box(requests,leading=lead),strict=True):
        r=rows[i]
        r["repair"]=asdict(g)
        r["ledger"]["repair"]=len(g.token_ids)
        repaired=short.complete_box(lead+g.text)
        if repaired:
            r.update(accepted=repaired,route="repair")
    retry=[i for i,r in enumerate(rows) if not valid(r["accepted"])]
    retry_pairs=[(pairs[i][0],derived_seed(pairs[i][1],pairs[i][0].id,short.JOB+"-fresh-restart")) for i in retry]
    restarts(backend,router,rows,retry,retry_pairs,"restart")
    fallback=[i for i in retry if not valid(rows[i]["accepted"])]
    restarts(backend,router,rows,fallback,[pairs[i] for i in fallback],"fallback")
    for r,(p,_) in zip(rows,pairs,strict=True):
        r.update(correct=short.score(p,r["accepted"]),output_tokens=sum(r["ledger"].values()))
    return rows


def restarts(backend,router,rows,ids,pairs,name):
    if not ids:
        return
    states,actions=original_pass(backend,router,pairs,short.JOB+"-"+name)
    for j,i in enumerate(ids):
        r=rows[i]
        s=states[j]
        raw=actions.get(j)
        output=restart_payload(raw)
        r.update(route=name,accepted=output["text"])
        r[name]=dict(state=s.to_dict(),raw=raw)
        r["ledger"][name]=len(s.reasoning)+output["generated_tokens"]


def vector(state):
    v=features(state)
    claim=verification(state.text)
    return np.asarray([v[2],v[3],v[4],v[5],v[6],v[7],
                       float(claim is not None and not claim["valid"]),
                       float(short.complete_box(state.text) is not None),
                       float(state.finish_reason!="length")])


def choose(frozen, state):
    x=vector(state)
    design=np.r_[1.,(x-frozen["mean"])/frozen["scale"]]
    c=np.clip(design@np.asarray(frozen["cost"]),64,12000)
    g=np.clip(design@np.asarray(frozen["gain"]),-1,1)
    return choose_values(g,c,state.finish_reason=="length",frozen["recipe"]),c,g


def choose_values(gain,cost,can_extend,recipe):
    if not can_extend or recipe.get("always_stop"):
        return 0
    possible=[(gain[a]-recipe["price"]*(cost[a]-cost[0])/512,a)
              for a in (1,2) if gain[a]>=recipe["floor"]]
    value,index=max([(0.,0),*possible],key=lambda x:(x[0],-x[1]))
    return index


def archived_rows():
    audit=json.loads((ARCHIVE/"AUDIT.json").read_text())
    assert audit["questions"]==80
    result={}
    for row in read_jsonl(ARCHIVE/"batches.jsonl"):
        key=row["seed"]
        for s,b in zip(row["arms"]["early64-384"]["rows"],row["arms"]["original70"]["rows"],strict=True):
            assert (s["problem_id"],s["seed"])==(b["problem_id"],b["seed"])
            result[(s["problem_id"],key)]=(s,b)
    assert len(result)==160
    return result


def collect(reg,dest):
    plan=verify_inputs(reg,digest(reg))
    backend,router,bank=backend_for(reg,plan)
    assert set(bank)==set(plan["ids"])
    archive=archived_rows() if plan["development"] else {}
    frozen=None if plan["development"] else json.loads(FROZEN.read_text())
    dest.mkdir(parents=True,exist_ok=False)
    stats=dict(status="running",states=0,errors=0,model=backend.metadata,started_utc=utc(),
               registration_sha256=digest(reg))
    write(dest/"manifest.json",stats)
    deadline=time()+9600
    try:
        warm=backend.prepare("What is one plus two?")
        backend.generate_many([(warm,24,99641+i,True) for i in range(BATCH)])
        with (dest/"batches.jsonl").open("x") as f:
            for group,start in enumerate(range(0,len(bank),BATCH)):
                ids=plan["ids"][start:start+BATCH]
                for seed in plan["seeds"]:
                    check_deadline(deadline)
                    batch=[(bank[x],seed) for x in ids]
                    old=[archive.get((x,seed)) for x in ids]
                    assert all(old) or not any(old)
                    before=perf_counter()
                    states=[State.from_dict(x[0]["prefix"]) for x in old] if all(old) else checkpoint(backend,batch,64)
                    prefix_time=perf_counter()-before
                    order=list(plan["arms"])
                    random.Random(derived_seed(seed,str(group),JOB+"-order")).shuffle(order)
                    arms={}
                    for arm in order:
                        now=perf_counter()
                        decision=None
                        if arm=="original70":
                            rows=[x[1] for x in old] if all(old) else short.original(backend,router,batch)
                            wall=perf_counter()-now
                        elif arm=="stop64" and all(old):
                            rows=[x[0] for x in old]
                            wall=None
                        else:
                            if arm=="gated":
                                decided=[choose(frozen,s) for s in states]
                                decision=[dict(action=ARMS[i],forecast=float(cost[i]),accuracy_gain=float(g[i]))
                                          for i,cost,g in decided]
                                steps=[STEPS[x["action"]] for x in decision]
                            else:
                                steps=[STEPS[arm]]*BATCH
                            expanded=extend(backend,batch,states,steps)
                            rows=finalizations(backend,router,batch,expanded)
                            wall=prefix_time+perf_counter()-now
                        if arm=="original70" and all(old):
                            wall=None
                        arms[arm]=dict(wall=wall,rows=rows,decision=decision)
                    append(f,dict(group=group,seed=seed,states=[s.to_dict() for s in states],arms=arms,
                                  archived_reference=bool(all(old)),order=order))
                    stats["states"]+=BATCH
                    write(dest/"manifest.json",stats)
                    print(json.dumps(dict(stage=reg.parent.name,states=stats["states"])),flush=True)
        stats["status"]="complete"
    except BaseException as e:
        stats.update(status="interrupted",errors=1,error=f"{type(e).__name__}: {e}")
        raise
    finally:
        stats["finished_utc"]=utc()
        write(dest/"manifest.json",stats)


def dev_samples(path):
    table=read_jsonl(path)
    ids, x, cost, correct, origin, original_cost, can = [],[],[],[],[],[],[]
    for b in table:
        for i,raw in enumerate(b["states"]):
            s=State.from_dict(raw)
            actions=[b["arms"][a]["rows"][i] for a in ARMS]
            y=b["arms"]["original70"]["rows"][i]
            assert all(r["problem_id"]==s.problem_id and r["seed"]==s.prefix_seed for r in [y,*actions])
            ids.append(s.problem_id)
            x.append(vector(s))
            cost.append([a["output_tokens"] for a in actions])
            correct.append([float(a["correct"]) for a in actions])
            origin.append(float(y["correct"]))
            original_cost.append(y["output_tokens"])
            can.append(s.finish_reason=="length")
    return ids,*map(np.asarray,(x,cost,correct,origin,original_cost,can))


def fit(x, cost, gains, alpha):
    w=np.ones(len(x))
    mean,scale=standardize(x,w)
    z=np.c_[w,(x-mean)/scale]
    return mean,scale,np.column_stack([ridge(z,c,w,alpha) for c in cost.T]),np.column_stack(
        [ridge(z,g,w,alpha) for g in gains.T])


def train(reg,dest):
    plan=verify_inputs(reg,digest(reg))
    manifest=json.loads((dest/"manifest.json").read_text())
    assert manifest["status"]=="complete" and manifest["states"]==256 and plan["development"]
    filename=dest/"batches.jsonl"
    ids,x,actual,correct,orig,original_cost,can=dev_samples(filename)
    assert len(set(ids))==128 and len(ids)==256
    groups=sorted(set(ids),key=lambda k:sha256((JOB+"-fold|"+k).encode()).digest())
    folds=np.asarray([{k:i%5 for i,k in enumerate(groups)}[p] for p in ids])
    gain=correct-correct[:,:1]
    criteria=[]
    for alpha in ALPHAS:
        cg=np.empty_like(gain)
        cc=np.empty_like(gain)
        for f in range(5):
            train_rows=folds!=f
            mean,scale,cost,g=fit(x[train_rows],actual[train_rows],gain[train_rows],alpha)
            test=~train_rows
            design=np.c_[np.ones(test.sum()),(x[test]-mean)/scale]
            cc[test]=np.clip(design@cost,64,12000)
            cg[test]=np.clip(design@g,-1,1)
        metric=float(((cg[:,1:]-gain[:,1:])**2).mean())
        wape=float(np.abs(cc-actual).sum()/actual.sum())
        criteria.append((metric+.25*wape**2,alpha,cc,cg,wape))
    _,alpha,pred,gain_pred,wape=min(criteria,key=lambda k:k[0])
    idx=np.arange(len(x))
    candidates=[]
    recipes=[{"price":p,"floor":f} for p,f in product(PRICES,FLOORS)]
    for recipe in recipes:
        choices=np.asarray([choose_values(g,c,extension,recipe)
                            for g,c,extension in zip(gain_pred,pred,can,strict=True)])
        a=float(correct[idx,choices].mean())
        tokens=float(actual[idx,choices].mean())
        candidates.append(dict(recipe=recipe,accuracy=a,output_tokens=tokens,
                              saving=float(1-tokens/original_cost.mean()),decisions=np.bincount(choices,minlength=3).tolist()))
    joint=[r for r in candidates if r["accuracy"]>=orig.mean()+.001 and r["saving"]>=.50]
    affordable=[r for r in candidates if r["saving"]>=.50]
    winner=max(joint or affordable or candidates,key=lambda r:(r["accuracy"],r["saving"]))
    mu,scale,cost,g=fit(x,actual,gain,alpha)
    frozen=dict(alpha=alpha,mean=mu.tolist(),scale=scale.tolist(),cost=cost.tolist(),gain=g.tolist(),
                recipe=winner["recipe"],winner=winner,joint_development=bool(joint),fit_question_ids=groups,
                development_hash=digest(filename),features=[
                    "question_chars","reasoning_chars","digits","equalities","newlines","uncertainty",
                    "failed_local_check","numeric_box_in_prefix","reasoning_ended"])
    write(FROZEN,frozen)
    fixed={a:dict(accuracy=float(correct[:,i].mean()),output_tokens=float(actual[:,i].mean()))
           for i,a in enumerate(ARMS)}
    fixed["original70"]=dict(accuracy=float(orig.mean()),output_tokens=float(original_cost.mean()))
    write(ROOT/"DEVELOPMENT.json",dict(questions=128,states=256,original_states_reused=160,folds=5,
        selected=winner,fixed=fixed,all_branch_wape=wape,candidate_count=len(candidates),candidates=candidates,
        frozen_sha256=digest(FROZEN)))
    print(json.dumps(dict(fixed=fixed,selected=winner,joint=bool(joint)),indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("register-dev","register-eval","collect","train"))
    parser.add_argument("--registration",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.mode.startswith("register-"):
        register(args.mode=="register-dev")
    elif args.mode=="collect":
        collect(args.registration,args.output)
    else:
        train(args.registration,args.output)
