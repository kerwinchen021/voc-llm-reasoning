"""Audit the eager branch table, reconstruct online choices and match empirical frontiers."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np

from scripts.audit_compare_study import digest, require
from scripts.audit_dense_stop import official
from scripts.audit_token004 import unpack
from scripts.measure_sequential_stopping import sample_seed
from scripts.plot_comparison import fixed_mixture_envelope
from scripts.plot_gain_study import minimum_cost_at_quality
from scripts.sequential_stopping import (BANK, STUDY, PRIVATE, LEVELS, MAX_ANSWER, REVISION, PRIMARY_PRICE,
                                         causal_features, fit, forecasts, policy_grid, policy_id, should_stop)
from scripts.verify_study_source import verify
from voc_baseline.grading import grade_answer
from voc_controller.pipeline import read_jsonl, write_json


def read(path):
    return json.loads(path.read_text())


def save_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def import_run(reader_python, reader_path):
    folder, destination = PRIVATE/"sequential", STUDY/"sequential"
    destination.mkdir(exist_ok=True)
    allocation = read(STUDY/"sequential-allocation.json")
    source = read(folder/"source.json")
    require(allocation["status"]=="stopped" and allocation["within_cap"] and allocation["archive_verified"] and
            allocation["archive_sha256"]==digest(folder/"results.tar.gz") and
            allocation["bundle_sha256"]==source["archive_sha256"]==digest(folder/"source.tar.gz") and
            allocation["source_commit"]==source["source_commit"], "Unverified source, allocation or archive")
    for path in (BANK/"manifest.json", BANK/"fit.jsonl", BANK/"evaluation.jsonl", STUDY/"PROTOCOL.md"):
        require(source["file_sha256"][str(path)]==digest(path),"Frozen input changed")
    shutil.copyfile(folder/"source.json",destination/"SOURCE_BUNDLE.json")
    (destination/"EXECUTED_SOURCE_COMMIT").write_text(source["source_commit"]+"\n")
    provenance = verify(destination)
    raw = folder/"raw"
    unpack(folder/"results.tar.gz", raw)
    require((raw/"exit_code.txt").read_text().strip()=="0" and "NVIDIA L4" in (raw/"hardware.csv").read_text(),
            "Incomplete GPU experiment")
    reg = read(BANK/"manifest.json")
    require(digest("outputs/pinned-gsm8k/train.parquet")==reg["official_train_sha256"],"Changed official gold")
    gold = official(reader_python,reader_path,splits=("train",))["train"]
    stage = raw/"sequential"
    manifest = read(stage/"manifest.json")
    backend, setting = manifest["backend"], manifest["settings"]
    require(manifest["status"]=="complete" and manifest["source"]==source["source_commit"] and
            setting["enforce_eager"] and setting["cudagraph_mode"]=="NONE" and not setting["cache"] and
            backend["resolved_revision"]==REVISION and backend["model_id"]==reg["model"] and
            backend["dtype"]=="float16" and backend["versions"]["vllm"]=="0.11.2" and
            manifest["think_end"]==151668 and manifest["levels"]==list(LEVELS) and manifest["seed"]==42 and
            manifest["batch"]==8 and manifest["final_cap"]==MAX_ANSWER and
            manifest["sampling"]=={"temperature":.6,"top_p":.95,"top_k":20}, "Different inference conditions")
    head = read(stage/"heads.json")
    require(digest(stage/"heads.json")==manifest["frozen_head_sha256"],"Unfrozen head")
    counts = {}
    roles, grades = {}, {}
    for role in ("fit","evaluation"):
        rows = read_jsonl(stage/(role+".jsonl"))
        bank = read_jsonl(BANK/(role+".jsonl"))
        require(len(rows)==reg[role] and [r["id"] for r in rows]==[r["id"] for r in bank],"Roster mismatch")
        n = 0
        for row, item in zip(rows,bank):
            pid=row["id"]
            require(pid.startswith("gsm8k:train:") and pid not in grades, "Repeated or non-training-split subject")
            official_row=gold[int(pid.rsplit(":",1)[1])]
            require(row["question"]==item["question"]==official_row["question"] and row["prompt"],"Subject changed")
            target=official_row["answer"].rsplit("####",1)[1].strip()
            if role=="fit":
                require(item["answer"]==target,"Fitting gold mismatch")
            else:
                require(set(item)=={"id","question"},"Evaluation gold delivered to service")
            observed = []
            prev=[]
            nodes=row["nodes"]
            require(0<len(nodes)<=len(LEVELS), "Incomplete path")
            for i,node in enumerate(nodes):
                ids=node["reason_ids"];ans=node["final_ids"];end=node["reason_finish"];level=LEVELS[i]
                require(node["level"]==level and ids[:len(prev)]==prev and 0<len(ids)-len(prev)<=128 and
                        node["reason_seed"]==sample_seed(pid,level,"reason") and
                        node["final_seed"]==sample_seed(pid,level,"final"),"Wrong prefix, checkpoint or seed")
                require((end=="length" and len(ids)==level) or (end=="think_end" and ids[-1]==151668) or
                        (end=="eos" and ids[-1] in manifest["eos_ids"]), "Changed boundary")
                require(end=="length" if i<len(nodes)-1 else (end!="length" or level==LEVELS[-1]),"Unaccounted branch")
                if end=="eos":
                    require(not ans and not node["suffix"] and not node["final_text"] and node["final_finish"] is None,
                            "Premature EOS must stay a failure")
                else:
                    suffix=[198,151668,271] if end=="length" else [271]
                    require(node["suffix"]==suffix and 0<len(ans)<=MAX_ANSWER and
                            ((node["final_finish"]=="eos" and ans[-1] in manifest["eos_ids"]) or
                             (node["final_finish"]=="length" and len(ans)==MAX_ANSWER)), "Different finalization")
                grade = grade_answer(node["final_text"],target,"numeric_v2")
                observed.append((grade.correct,len(ids)+len(ans)))
                prev=ids
                n+=1
            grades[pid]=observed
        roles[role],counts[role]=rows,n
    fitted=fit(roles["fit"])
    require(fitted["fit_ids"]==head["fit_ids"] and set(fitted["heads"])==set(head["heads"]), "Changed fit roster")
    for key, layer in fitted["heads"].items():
        for field, value in layer.items():
            np.testing.assert_allclose(value,head["heads"][key][field],rtol=1e-8,atol=1e-9)
    observations=read_jsonl(stage/"decisions.jsonl")
    seals={(r["id"],r["level"]):r for r in observations}
    require(len(seals)==len(observations)==counts["evaluation"],"Missing or duplicate sealed decisions")
    return allocation,provenance,reg,roles["evaluation"],head,grades,seals,counts


def evaluate(rows, head, grades, seals):
    grid=policy_grid()
    n, k=len(rows),len(grid)
    values=np.zeros((n,k,3))
    assignments=[]
    diagnostics=[]
    for i,row in enumerate(rows):
        nodes=row["nodes"];pid=row["id"];live=set(range(k));actual=grades[pid]
        for j,node in enumerate(nodes):
            level=node["level"];finish=node["reason_finish"]
            pred=None
            if finish=="length" and level<LEVELS[-1]:
                x=causal_features(row["question"],len(row["prompt"]),node["reason_text"])
                pred=forecasts(head,level,x)
                mean=np.asarray(head["heads"][str(level)]["intercept"]).reshape(-1,2)[:,1]*1024
                for d,cap in enumerate(LEVELS[j:]):
                    observed_correct,total=actual[min(j+d,len(nodes)-1)]
                    remaining=total-len(node["reason_ids"])
                    diagnostics.append(dict(id=pid,checkpoint=level,planned_cap=cap,correct=int(observed_correct),
                        predicted_probability=pred[d,0],actual_remaining=remaining,predicted_remaining=pred[d,1],
                        training_mean=mean[d],actual_increment=total-actual[j][1],
                        predicted_increment=pred[d,1]-pred[0,1],mean_increment=mean[d]-mean[0],
                        nominal_increment=cap-level))
            seal=seals[(pid,level)]
            if pred is None:
                require(seal["predictions"] is None,"Unexpected forecast")
            else:
                np.testing.assert_allclose(pred,seal["predictions"],atol=1e-9,rtol=1e-8)
            stopped={p for p in live if should_stop(grid[p],level,finish,pred)}
            require(seal["live"]==len(live) and sorted(map(policy_id,[grid[p] for p in stopped]))==sorted(seal["stopped"]),
                    "Online policy decision disagrees with causal replay")
            for p in sorted(stopped):
                correct,tokens=actual[j]
                values[i,p]=[correct,tokens,level]
                assignments.append(dict(id=pid,policy=policy_id(grid[p]),stop_level=level,
                                        actual_reason_tokens=len(node["reason_ids"]),full_tokens=tokens,correct=int(correct)))
            live-=stopped
        require(not live, "Unresolved decision")
    return grid,values,assignments,diagnostics


def prediction_errors(records, incremental=False):
    data = [r for r in records if not incremental or r["planned_cap"]>r["checkpoint"]]
    actual="actual_increment" if incremental else "actual_remaining"
    estimators=(["predicted_increment","mean_increment","nominal_increment"] if incremental
                else ["predicted_remaining","training_mean"])
    result={"plan_rows":len(data),"questions":len({r["id"] for r in data})}
    for name in estimators:
        errors=np.asarray([r[name]-r[actual] for r in data])
        result[name]=dict(mae=float(np.mean(abs(errors))),bias=float(errors.mean()),
                          rmse=float(np.sqrt(np.mean(errors**2))))
    return result


def explain_primary(rows, head, grades, assignments):
    """Show the two alternatives the primary rule considered along its deployed path."""
    cap=384
    primary=policy_id(("predicted_cost",cap,PRIMARY_PRICE))
    stops={r["id"]:r["stop_level"] for r in assignments if r["policy"]==primary}
    records=[]
    for trace in rows:
        pid=trace["id"]; nodes=trace["nodes"]
        for j,node in enumerate(nodes):
            level=node["level"]
            if level>stops[pid]:
                break
            action="STOP" if level==stops[pid] else "CONTINUE"
            record=dict(id=pid,checkpoint=level,action=action,reason="estimated_utility",
                        best_later_cap=None,stop_probability=None,later_probability=None,stop_remaining_tokens=None,
                        later_remaining_tokens=None,predicted_extra_tokens=None,predicted_gain_pp=None,
                        net_utility_gain_pp=None,realized_extra_tokens=None,realized_gain_pp=None)
            if node["reason_finish"]!="length":
                record["reason"]="natural_boundary" if node["reason_finish"]=="think_end" else "premature_eos"
            elif level==cap:
                record["reason"]="hard_cap"
            else:
                forecast=forecasts(head,level,causal_features(trace["question"],len(trace["prompt"]),node["reason_text"]))
                available=[d for d in LEVELS if level<=d<=cap]
                forecast=forecast[:len(available)]
                utility=forecast[:,0]-PRIMARY_PRICE*forecast[:,1]/1024
                index=1+int(np.argmax(utility[1:]))
                delta=utility[index]-utility[0]
                require((delta>1e-12)==(action=="CONTINUE"),"Explanation differs from sealed action")
                now=grades[pid][j]
                later=grades[pid][min(len(nodes)-1,j+index)]
                record.update(best_later_cap=available[index],stop_probability=forecast[0,0],
                    later_probability=forecast[index,0],stop_remaining_tokens=forecast[0,1],
                    later_remaining_tokens=forecast[index,1],predicted_extra_tokens=forecast[index,1]-forecast[0,1],
                    predicted_gain_pp=100*(forecast[index,0]-forecast[0,0]),net_utility_gain_pp=100*delta,
                    realized_extra_tokens=later[1]-now[1],realized_gain_pp=100*(int(later[0])-int(now[0])))
            records.append(record)
    return records


def uncertainty(observed, draws):
    finite=np.isfinite(draws)
    return dict(value=float(observed) if np.isfinite(observed) else None,
                paired_95=np.quantile(draws,[.025,.975]).tolist() if finite.all() else None,
                jointly_feasible_fraction=float(finite.mean()))


def matched_metrics(values,grid,reg,boot):
    n=len(values)
    by_policy=values[:,:,:2].mean(axis=0)
    all_means=np.concatenate([by_policy[None],(boot@values[:,:,:2].reshape(n,-1)).reshape(len(boot),len(grid),2)])
    all_means[:,:,0]=np.clip(all_means[:,:,0],0,1)
    groups={"voc":[i for i,p in enumerate(grid) if p[0]=="predicted_cost"],
            "baseline":[i for i,p in enumerate(grid) if p[0] in reg["baseline_families"]]}
    # Identical decisions at every question imply identical outcomes in every paired resample.
    for name,ids in groups.items():
        seen=set();unique=[]
        for i in ids:
            path=values[:,i,2].tobytes()
            if path not in seen:
                seen.add(path);unique.append(i)
        groups[name]=unique
    output=[]
    for mode in ("accuracy","tokens"):
        col=0 if mode=="accuracy" else 1
        config=reg["matched_accuracy_targets" if mode=="accuracy" else "matched_token_targets"]
        targets=[(str(t),np.full(len(all_means),t)) for t in config]
        for cap in reg["reference_caps"]:
            targets.append((f"Fixed{cap}",all_means[:,grid.index(("fixed",cap,0.)),col]))
        for label,target in targets:
            estimates={};discrete={};point_ids={}
            for name,ids in groups.items():
                costs=all_means[:,ids,1].T;acc=all_means[:,ids,0].T
                if mode=="accuracy":
                    estimates[name]=minimum_cost_at_quality(costs,acc,target)
                    eligible=[i for i in ids if by_policy[i,0]>=target[0]-1e-12]
                    pick=min(eligible,key=lambda i:by_policy[i,1],default=None)
                else:
                    estimates[name]=fixed_mixture_envelope(costs,acc,target)
                    eligible=[i for i in ids if by_policy[i,1]<=target[0]+1e-9]
                    pick=max(eligible,key=lambda i:by_policy[i,0],default=None)
                point_ids[name]=policy_id(grid[pick]) if pick is not None else None
                discrete[name]=float(by_policy[pick,1-col]) if pick is not None else None
            v,b=estimates["voc"],estimates["baseline"]
            difference=100*(1-v/b) if mode=="accuracy" else 100*(v-b)
            output.append(dict(match=mode,label=label,target=float(target[0]),
                voc=float(v[0]) if np.isfinite(v[0]) else None,baseline=float(b[0]) if np.isfinite(b[0]) else None,
                discrete_voc=discrete["voc"],discrete_baseline=discrete["baseline"],
                discrete_voc_policy=point_ids["voc"],discrete_baseline_policy=point_ids["baseline"],
                **uncertainty(difference[0],difference[1:])))
    return output


def analyze(reader_python, reader_path):
    allocation,provenance,reg,rows,head,grades,seals,counts=import_run(reader_python,reader_path)
    grid,values,assignments,forecasts_rows=evaluate(rows,head,grades,seals)
    n=len(rows)
    boot=np.random.default_rng(20261113).multinomial(n,np.full(n,1/n),size=reg["bootstrap_question_samples"])/n
    measurements=[]
    for i,(family,cap,parameter) in enumerate(grid):
        acc,tokens,levels=values[:,i,:].T
        measurements.append(dict(policy=policy_id(grid[i]),family=family,cap=cap,parameter=parameter,
            correct=int(acc.sum()),questions=n,accuracy=float(acc.mean()),tokens=float(tokens.mean()),
            stopped_before_cap=int(np.sum(levels<cap)),**{f"stop_{d}":int(np.sum(levels==d)) for d in LEVELS}))
    primary=grid.index(("predicted_cost",384,PRIMARY_PRICE))
    contrasts={}
    for family,p in (("fixed",0.),("constant_cost",PRIMARY_PRICE),("gain_only",0.),("confidence",.75)):
        ref=grid.index((family,384,p));a,t,s=values[:,primary,:].T;b,u,h=values[:,ref,:].T
        contrasts[policy_id(grid[ref])]=dict(candidate=policy_id(grid[primary]),decision_changes=int((s!=h).sum()),
            new_correct=int((a>b).sum()),old_correct_lost=int((a<b).sum()),
            accuracy_difference_pp=uncertainty(100*(a-b).mean(),100*(boot@(a-b))),
            tokens_saved_percent=uncertainty(100*(1-t.mean()/u.mean()),100*(1-(boot@t)/(boot@u))))
    matched=matched_metrics(values,grid,reg,boot)
    diagnostics=dict(remaining=prediction_errors(forecasts_rows),incremental=prediction_errors(forecasts_rows,True))
    source=PRIVATE/"sequential"
    public=STUDY/"sequential"
    shutil.copyfile(source/"results.tar.gz",public/"results.tar.gz")
    shutil.copyfile(source/"raw/sequential/heads.json",STUDY/"heads.json")
    save_csv(STUDY/"measurements.csv",measurements)
    save_csv(STUDY/"decisions.csv",assignments)
    save_csv(STUDY/"token-forecasts.csv",forecasts_rows)
    save_csv(STUDY/"planner-explain.csv",explain_primary(rows,head,grades,assignments))
    save_csv(STUDY/"matched.csv",matched)
    result=dict(distinct_questions=n,configurations=len(grid),counts=counts,comparisons=contrasts,
                matched=matched,cost_forecasts=diagnostics,allocation=allocation)
    write_json(STUDY/"RESULTS.json",result)
    write_json(public/"AUDIT.json",dict(status="passed",source=provenance,archive_sha256=allocation["archive_sha256"],
               official_regraded_forks=counts,fitting_weights_reproduced=True,online_choices_reproduced=len(assignments),
               actual_eager_only=True,shared_prefix_and_sample_schedule_verified=True))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--reader-python")
    parser.add_argument("--reader-path")
    args=parser.parse_args()
    print(json.dumps(analyze(args.reader_python,args.reader_path),indent=2))
