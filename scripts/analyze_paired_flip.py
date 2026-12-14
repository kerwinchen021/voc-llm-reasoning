"""Verify the validation lock and measure frozen deployment and exactly matched frontiers."""
import argparse
import csv
import json
import shutil

import numpy as np

from scripts.analyze_sequential_stopping import save_csv, uncertainty
from scripts.audit_compare_study import digest, require
from scripts.audit_dense_stop import official
from scripts.audit_token004 import unpack
from scripts.measure_paired_flip import test_names
from scripts.measure_sequential_stopping import sample_seed
from scripts.paired_flip_stopping import (BANK, STUDY, PRIVATE, PREVIOUS, VAL_N, TEST_N, ANCHOR, FIX384,
    EXPOSURES, QUALITY_TARGETS, TOKEN_TARGETS, fit_heads, grid, mixture, observations, read, select, table, upper_hull)
from scripts.plot_comparison import fixed_mixture_envelope
from scripts.plot_gain_study import minimum_cost_at_quality
from scripts.sequential_stopping import LEVELS, MAX_ANSWER, MODEL_ID, REVISION
from scripts.verify_study_source import verify
from voc_controller.pipeline import read_jsonl, write_json


def audit_paths(rows, bank, manifest, official_rows, role):
    require([r["id"] for r in rows]==[r["id"] for r in bank],"Unexpected or missing questions")
    answers={}
    nodes_total=0
    for trace,q in zip(rows,bank,strict=True):
        pid=q["id"]
        require(pid.startswith("gsm8k:train:") and pid not in answers,"Invalid or repeated study ID")
        official_row=official_rows[int(pid.split(":")[-1])]
        answers[pid]=official_row["answer"].rsplit("####",1)[1].strip()
        require(q["question"]==trace["question"]==official_row["question"] and bool(trace["prompt"]),"Wrong question")
        if role=="test":
            require(set(q)=={"id","question"},"Test bank contains answers")
        else:
            require(q["answer"]==answers[pid],"Wrong validation answer")
        previous=[]
        nodes=trace["nodes"]
        require(0<len(nodes)<=len(LEVELS),"Invalid trace length")
        for index,node in enumerate(nodes):
            reason=node["reason_ids"];answer=node["final_ids"];finish=node["reason_finish"];level=LEVELS[index]
            require(node["level"]==level and reason[:len(previous)]==previous and 0<len(reason)-len(previous)<=128
                    and node["reason_seed"]==sample_seed(pid,level,"reason") and node["final_seed"]==sample_seed(pid,level,"final"),
                    "Mismatch in checkpoint, prefix or branch seeds")
            require((finish=="length" and len(reason)==level) or
                    (finish=="think_end" and reason[-1]==manifest["think_end"]) or
                    (finish=="eos" and reason[-1] in manifest["eos_ids"]),"Changed reasoning boundary")
            require(finish=="length" if index<len(nodes)-1 else finish!="length" or level==LEVELS[-1],"Missing continuation")
            if finish=="eos":
                require(not node["suffix"] and not answer and not node["final_text"] and node["final_finish"] is None,
                        "Premature EOS must remain an empty answer")
            else:
                require(node["suffix"]==([198,151668,271] if finish=="length" else [271]) and 0<len(answer)<=MAX_ANSWER and
                        ((node["final_finish"]=="length" and len(answer)==MAX_ANSWER) or
                         (node["final_finish"]=="eos" and answer[-1] in manifest["eos_ids"])),"Incomplete finalization")
            previous=reason
            nodes_total+=1
    return answers,nodes_total


def import_run(reader_python,reader_path):
    folder=PRIVATE/"flip"
    public=STUDY/"flip"
    public.mkdir(exist_ok=True)
    reg=read(BANK/"manifest.json")
    alloc=read(STUDY/"flip-allocation.json")
    source=read(folder/"source.json")
    require(alloc["archive_verified"] and alloc["within_cap"] and alloc["status"]=="stopped"
            and alloc["source_commit"]==source["source_commit"] and alloc["archive_sha256"]==digest(folder/"results.tar.gz")
            and alloc["bundle_sha256"]==source["archive_sha256"]==digest(folder/"source.tar.gz"),"Unverified provider archive")
    frozen=[STUDY/"PROTOCOL.md",STUDY/"heads.json",PREVIOUS/"heads.json",BANK/"manifest.json",BANK/"validation.jsonl",BANK/"test.jsonl"]
    require(all(source["file_sha256"][str(p)]==digest(p) for p in frozen),"Frozen registration changed")
    require(reg["official_train_sha256"]==digest("outputs/pinned-gsm8k/train.parquet"),"Wrong official source")
    shutil.copyfile(folder/"source.json",public/"SOURCE_BUNDLE.json")
    (public/"EXECUTED_SOURCE_COMMIT").write_text(source["source_commit"]+"\n")
    provenance=verify(public)
    unpack(folder/"results.tar.gz",folder/"raw")
    raw=folder/"raw"
    require((raw/"exit_code.txt").read_text().strip()=="0" and "NVIDIA L4" in (raw/"hardware.csv").read_text(),"Incomplete L4 run")
    stage=raw/"flip"
    run=read(stage/"manifest.json")
    setting=run["settings"];back=run["backend"]
    require(run["status"]=="complete" and run["source"]==source["source_commit"] and run["register_sha256"]==digest(BANK/"manifest.json")
            and setting["enforce_eager"] and setting["cudagraph_mode"]=="NONE" and not setting["cache"]
            and back["model_id"]==MODEL_ID and back["resolved_revision"]==REVISION and back["dtype"]=="float16"
            and back["versions"]["vllm"]=="0.11.2" and run["levels"]==list(LEVELS) and run["seed"]==42
            and run["batch"]==8 and run["think_end"]==151668 and run["final_cap"]==MAX_ANSWER
            and run["sampling"]==dict(temperature=.6,top_p=.95,top_k=20),"Inference conditions changed")
    model,old=read(STUDY/"heads.json"),read(PREVIOUS/"heads.json")
    require(digest(STUDY/"heads.json")==reg["heads_sha256"] and digest(PREVIOUS/"heads.json")==reg["old_heads_sha256"],
            "Different fitted model")
    official_data=official(reader_python,reader_path,splits=("train",))["train"]
    training_archive=PREVIOUS/"sequential/results.tar.gz"
    require(digest(training_archive)==reg["prior_archive_sha256"],"Changed paired training archive")
    unpack(training_archive,PRIVATE/"training-audit")
    training=[r for role in ("fit","evaluation")
              for r in read_jsonl(PRIVATE/"training-audit/sequential"/(role+".jsonl"))]
    train_gold={}
    for trace in training:
        official_row=official_data[int(trace["id"].split(":")[-1])]
        require(trace["question"]==official_row["question"],"Changed model-training question")
        train_gold[trace["id"]]=official_row["answer"].rsplit("####",1)[1].strip()
    fitted=fit_heads(training,train_gold)
    require(fitted["training_ids"]==model["training_ids"] and
            fitted["training_transitions"]==model["training_transitions"],"Different training interventions")
    for key in ("paired","absolute"):
        for name,value in fitted[key].items():
            np.testing.assert_allclose(value,model[key][name],rtol=1e-8,atol=1e-9)
    require(fitted["incremental_tokens"]==model["incremental_tokens"],"Changed training cost estimates")
    for level,head in fitted["refit"]["heads"].items():
        for field,value in head.items():
            np.testing.assert_allclose(value,model["refit"]["heads"][level][field],rtol=1e-8,atol=1e-9)
    rows,gold,counts={},{},{}
    for role in ("validation","test"):
        rows[role]=read_jsonl(stage/(role+".jsonl"))
        bank=read_jsonl(BANK/(role+".jsonl"))
        require(len(bank)==reg[role] and digest(BANK/(role+".jsonl"))==reg[role+"_sha256"],"Wrong registered split")
        gold[role],counts[role]=audit_paths(rows[role],bank,run,official_data,role)
    sets=[set(model["training_ids"]),set(gold["validation"]),set(gold["test"])]
    require([len(s) for s in sets]==[320,VAL_N,TEST_N] and len(set.union(*sets))==sum(map(len,sets)),"Bank leakage")
    lock=read(stage/"validation-lock.json")
    require(digest(stage/"validation-lock.json")==run["validation_lock_sha256"] and
            select(rows["validation"],gold["validation"],model,old)==lock,"Validation lock did not reproduce")
    all_names=test_names(lock)
    require(run["selected_names"]==all_names,"Changed test menu")
    choices=read_jsonl(stage/"decisions.jsonl")
    seals={(r["id"],r["level"]):r for r in choices}
    require(len(seals)==len(choices)==counts["test"],"Incomplete or duplicate decisions")
    values=table(rows["test"],gold["test"],model,old,all_names,seals=seals)
    shutil.copyfile(stage/"validation-lock.json",STUDY/"validation-lock.json")
    shutil.copyfile(folder/"results.tar.gz",public/"results.tar.gz")
    write_json(public/"AUDIT.json",dict(status="passed",archive_sha256=alloc["archive_sha256"],source=provenance,
        validation_lock_sha256=run["validation_lock_sha256"],reproduced_validation_selection=True,reproduced_fitting_weights=True,
        test_questions=TEST_N,validation_questions=VAL_N,physical_branches=counts,online_decisions_reproduced=len(values)*len(all_names),
        settings=setting,shared_prefixes_and_seeds=True,online_test_gold=False))
    return alloc,lock,rows["test"],gold["test"],all_names,values,seals,counts


def contrast(a,b,boot):
    # Each row is one question; mixtures can have fractional expected correctness.
    ac,at=a[:,:2].T
    bc,bt=b[:,:2].T
    result=dict(voc_accuracy=float(ac.mean()),baseline_accuracy=float(bc.mean()),
                voc_tokens=float(at.mean()),baseline_tokens=float(bt.mean()),
                accuracy_delta_pp=uncertainty(100*(ac-bc).mean(),100*(boot@(ac-bc))),
                tokens_saved_pct=uncertainty(100*(1-at.mean()/bt.mean()),100*(1-(boot@at)/(boot@bt))))
    return result


def matches(values,names,menus,mode,target,means):
    result={}
    col=0 if mode=="accuracy" else 1
    for family,menu in menus.items():
        idx=[names.index(p) for p in menu]
        # Bootstrap resampling preserves identical paths; a shared numerical result alone is insufficient.
        unique={}
        for j in idx:
            unique.setdefault(values[:,j,2].tobytes(),j)
        ids=list(unique.values())
        a=means[:,ids,0].T
        t=means[:,ids,1].T
        estimate=minimum_cost_at_quality(t,a,target) if mode=="accuracy" else fixed_mixture_envelope(t,a,target)
        hull=upper_hull([(means[0,j,1],means[0,j,0],names[j]) for j in ids])
        recipe=mixture(hull,mode,target)
        if recipe:
            lp=sum(w*means[0,names.index(p),1-col] for p,w in recipe)
            require(abs(lp-estimate[0])<1e-7,"Frontier weights do not reproduce matched outcome")
        else:
            require(not np.isfinite(estimate[0]),"Unsupported match")
        feasible=[j for j in idx if (means[0,j,0]>=target-1e-12 if mode=="accuracy" else means[0,j,1]<=target+1e-9)]
        pure=min(feasible,key=lambda j:(means[0,j,1],-means[0,j,0],names[j])) if mode=="accuracy" and feasible else (
            min(feasible,key=lambda j:(-means[0,j,0],means[0,j,1],names[j])) if feasible else None)
        result[family]=(estimate,recipe,pure)
    v,b=result["voc"][0],result["baseline"][0]
    delta=100*(1-v/b) if mode=="accuracy" else 100*(v-b)
    out=dict(match=mode,target=target,**uncertainty(delta[0],delta[1:]))
    for f,(est,recipe,pure) in result.items():
        out[f]=float(est[0]) if np.isfinite(est[0]) else None
        out[f+"_mixture"]=recipe
        out[f+"_pure"]=names[pure] if pure is not None else None
        out[f+"_pure_value"]=float(means[0,pure,1-col]) if pure is not None else None
    return out


def expected(recipe,values,names):
    return sum(w*values[:,names.index(p),:] for p,w in recipe)


def freeze_results(values,names,lock,boot):
    rows=[]
    for mode,targets in (("tokens",TOKEN_TARGETS),("accuracy",QUALITY_TARGETS)):
        for t in targets:
            choices={f:lock["recipes"][f][mode][str(t)] for f in ("voc","baseline")}
            record=dict(match=mode,target=t,voc_recipe=choices["voc"],baseline_recipe=choices["baseline"])
            for f,recipe in choices.items():
                if recipe:
                    x=expected(recipe,values,names)
                    stopped=sum(w*np.mean(values[:,names.index(p),2]==128) for p,w in recipe)
                    record.update({f+"_accuracy":float(x[:,0].mean()),f+"_tokens":float(x[:,1].mean()),
                                   f+"_first_stop_fraction":float(stopped)})
            if all(choices.values()):
                a,b=[expected(choices[f],values,names) for f in ("voc","baseline")]
                record.update(contrast(a,b,boot))
            rows.append(record)
    return rows


def describe_policy(names,values,menu):
    rows=[]
    for j,p in enumerate(names):
        a,t,stop_levels=values[:,j].T
        rows.append(dict(policy=p,voc=p in menu["voc"],baseline=p in menu["baseline"],correct=int(a.sum()),n=len(a),
                         accuracy=float(a.mean()),full_tokens=float(t.mean()),**{f"stop{d}":int(np.sum(stop_levels==d)) for d in LEVELS}))
    return rows


def first_step(rows,gold,values,names,lock,seals):
    from scipy.stats import rankdata
    lookup={p:names.index(p) for p in (ANCHOR,lock["primary_384"],FIX384)}
    opening=[]
    for i,trace in enumerate(rows):
        pid=trace["id"];nodes=trace["nodes"];first=nodes[0]
        outcomes=observations(trace,gold[pid]);now=outcomes[0];later=outcomes[min(2,len(nodes)-1)]
        path={label:int(values[i,j,2]) for label,j in lookup.items()}
        final=[int(values[i,lookup[p],0]) for p in (ANCHOR,lock["primary_384"])]
        pred=seals[pid,128]["predictions"]
        opening.append(dict(id=pid,forced=first["reason_finish"]!="length",stop_correct=now[0],
            cap384_correct=later[0],flip_384=EXPOSURES[2*now[0]+later[0]],
            old_stop_level=path[ANCHOR],voc_stop_level=path[lock["primary_384"]],old_correct=final[0],voc_correct=final[1],
            predicted_rescue=pred["rescue"][1] if pred else None,predicted_spoil=pred["spoil"][1] if pred else None))
    summary={}
    for method in ("old","voc"):
        group={}
        for category in ("continued","discretionary_stop","forced"):
            selected=[r for r in opening if ("forced" if r["forced"] else
                        "discretionary_stop" if r[method+"_stop_level"]==128 else "continued")==category]
            group[category]=dict(n=len(selected),fixed384_transitions={s:sum(r["flip_384"]==s for r in selected) for s in EXPOSURES},
                deployed_transitions={s:sum(EXPOSURES[2*r["stop_correct"]+r[method+"_correct"]]==s for r in selected) for s in EXPOSURES})
        summary[method]=group
    calibration={}
    eligible=[r for r in opening if not r["forced"]]
    for outcome in ("rescue","spoil"):
        p=np.asarray([r["predicted_"+outcome] for r in eligible])
        y=np.asarray([r["flip_384"]==outcome for r in eligible])
        n1=y.sum();n0=len(y)-n1
        auc=float((rankdata(p)[y].sum()-n1*(n1+1)/2)/(n1*n0)) if n1 and n0 else None
        calibration[outcome]=dict(n=len(y),cases=int(n1),predicted_mean=float(p.mean()),realized_rate=float(y.mean()),
                                  brier=float(np.mean((p-y)**2)),auc=auc)
    order=sorted(eligible,key=lambda r:(r["predicted_rescue"]-r["predicted_spoil"],r["id"]))
    quartiles=[]
    for i,part in enumerate(np.array_split(np.arange(len(order)),4),1):
        bucket=[order[j] for j in part]
        actual=np.asarray([r["cap384_correct"]-r["stop_correct"] for r in bucket])
        quartiles.append(dict(quartile=i,n=len(bucket),
            predicted_net_pp=float(100*np.mean([r["predicted_rescue"]-r["predicted_spoil"] for r in bucket])),
            rescue=int((actual==1).sum()),spoil=int((actual==-1).sum()),observed_net_pp=float(100*actual.mean())))
    calibration["net_gain_quartiles"]=quartiles
    return opening,summary,calibration


def csv_records(path,rows):
    keys=list(dict.fromkeys(key for r in rows for key in r))
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=keys,lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,separators=(",",":")) if isinstance(v,(list,dict)) else v for k,v in row.items()})


def stress_test(rows,gold,values,names,menus):
    controls=[p for p in grid() if not p.startswith("flip/")]
    actual=table(rows,gold,read(STUDY/"heads.json"),read(PREVIOUS/"heads.json"),controls)
    for j,p in enumerate(controls):
        if p in names:
            np.testing.assert_array_equal(actual[:,j,:],values[:,names.index(p),:])
    results=describe_policy(controls,actual,menus)
    save_csv(STUDY/"all-baselines.csv",results)
    a=values.mean(axis=0);b=actual.mean(axis=0)
    hull_v=upper_hull([(a[names.index(p),1],a[names.index(p),0],p) for p in menus["voc"]])
    hull_b=upper_hull([(b[j,1],b[j,0],p) for j,p in enumerate(controls)])
    out=[]
    for mode,targets in (("tokens",TOKEN_TARGETS),("accuracy",QUALITY_TARGETS)):
        for target in targets:
            r=dict(match=mode,target=target)
            for key,hull,means,labels in (("voc",hull_v,a,names),("all_baselines",hull_b,b,controls)):
                recipe=mixture(hull,mode,target)
                r[key+"_recipe"]=recipe
                r[key]=float(sum(w*means[labels.index(p),0 if mode=="tokens" else 1] for p,w in recipe)) if recipe else None
            v,best=r["voc"],r["all_baselines"]
            r["value"]=(100*(1-v/best) if mode=="accuracy" else 100*(v-best)) if v is not None and best is not None else None
            out.append(r)
    return out


def analyze(reader_python,reader_path):
    alloc,lock,rows,gold,names,values,seals,counts=import_run(reader_python,reader_path)
    boot=np.random.default_rng(6111342).multinomial(TEST_N,np.full(TEST_N,1/TEST_N),size=2000)/TEST_N
    means=(boot@values[:,:,:2].reshape(TEST_N,-1)).reshape(len(boot),len(names),2)
    means=np.concatenate([values[None,:,:,:2].mean(axis=1),means])
    means[:,:,0]=np.clip(means[:,:,0],0,1)
    matched=[matches(values,names,lock["menus"],mode,t,means) for mode,targets in
             (("accuracy",QUALITY_TARGETS),("tokens",TOKEN_TARGETS)) for t in targets]
    frozen=freeze_results(values,names,lock,boot)
    opening,opening_summary,predictions=first_step(rows,gold,values,names,lock,seals)
    primary=lock["primary_384"]
    direct={}
    for comp in (ANCHOR,FIX384):
        a,b=values[:,names.index(primary)],values[:,names.index(comp)]
        direct[comp]=dict(**contrast(a,b,boot),gained=int((a[:,0]>b[:,0]).sum()),lost=int((a[:,0]<b[:,0]).sum()),
                          voc_first_stops=int((a[:,2]==128).sum()),baseline_first_stops=int((b[:,2]==128).sum()))
    configs=describe_policy(names,values,lock["menus"])
    save_csv(STUDY/"measurements.csv",configs)
    save_csv(STUDY/"first-checkpoint.csv",opening)
    csv_records(STUDY/"matched.csv",matched)
    csv_records(STUDY/"frozen-recipes.csv",frozen)
    decisions=[]
    for i,r in enumerate(rows):
        for j,p in enumerate(names):
            a,t,level=values[i,j]
            decisions.append(dict(id=r["id"],policy=p,full_tokens=int(t),correct=int(a),stop_level=int(level)))
    save_csv(STUDY/"test-decisions.csv",decisions)
    stress=stress_test(rows,gold,values,names,lock["menus"])
    csv_records(STUDY/"all-baseline-matches.csv",stress)
    result=dict(training_n=320,validation_n=VAL_N,test_n=TEST_N,counts=counts,selected_menus=lock["menus"],
        primary_384=primary,comparisons=direct,matched=matched,frozen=frozen,all_baseline_stress=stress,
        first_step=opening_summary,first_step_predictions=predictions,validation_candidates=len(grid()),
        pooled_baseline_candidates=sum(not p.startswith("flip/") for p in grid()),sealed_test_policies=len(names),
        allocation=alloc)
    write_json(STUDY/"RESULTS.json",result)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--reader-python")
    parser.add_argument("--reader-path")
    args=parser.parse_args()
    answer=analyze(args.reader_python,args.reader_path)
    print(json.dumps({k:answer[k] for k in ("counts","primary_384","comparisons","first_step")},indent=2))
