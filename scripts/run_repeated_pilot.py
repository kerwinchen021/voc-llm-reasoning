"""Real GPU collection, training, validation lock, and sealed fresh evaluation."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import time

import numpy as np

from scripts.audit_compare_study import digest, require
from scripts.repeated_pilot_design import BANK, CAPS, COUNTS, REPEATS, FINAL_CAP, sample_seed, validate_bank
from scripts.repeated_pilot_model import fit_models, decisions, select_validation
from scripts.semantic_features import FrozenFeatures
from voc_baseline.config import ModelConfig, SamplingConfig
from voc_baseline.inference import Generation
from voc_controller.pipeline import read_jsonl, write_json
from voc_controller.state import State


def prefix_hash(row):
    return __import__("hashlib").sha256(json.dumps(row["prompt_ids"]+row["prefix_ids"],separators=(",",":")).encode()).hexdigest()


def hidden_hash(hidden):
    return __import__("hashlib").sha256(np.ascontiguousarray(hidden,dtype=np.float32).tobytes()).hexdigest()


def check_deadline(deadline):
    require(time.time()<deadline-120, "Study deadline reached; preserve completed records and inactivate instance")


def prefixes(backend, questions):
    prompts = [backend.prepare(q["question"]) for q in questions]
    start = time.perf_counter()
    gens = backend.generate_many([(p,128,sample_seed(q["id"],-1,128,"prefix"),True)
                                  for p,q in zip(prompts,questions,strict=True)])
    wall = time.perf_counter()-start
    rows = []
    for q,p,g in zip(questions,prompts,gens,strict=True):
        require(0<len(g.token_ids)<=128 and g.finish_reason in ("length","think_end","eos"), "Invalid prefix")
        require(g.finish_reason!="length" or len(g.token_ids)==128,"Short length-limited prefix")
        r = dict(id=q["id"],question=q["question"],prompt_ids=p,prefix_ids=g.token_ids,
                 prefix_text=g.text,prefix_finish=g.finish_reason,prefix_seed=sample_seed(q["id"],-1,128,"prefix"),
                 prefix_engine_s=g.elapsed_s,prefix_batch_s=wall,rollouts=[])
        r["prefix_sha256"] = prefix_hash(r)
        rows.append(r)
    return rows


def features(extractor, rows):
    states = [State(r["id"],r["question"],tuple(r["prompt_ids"]),tuple(r["prefix_ids"]),
                    r["prefix_text"],r["prefix_finish"],FINAL_CAP+256,r["prefix_seed"],r["prefix_engine_s"])
              for r in rows]
    hidden, timing = extractor.extract(states)
    require(timing["prefix_sha256"]==[prefix_hash(r) for r in rows],"Features did not use exact prefixes")
    return hidden,timing


def collect_actions(backend, rows, repeats, deadline, batch_log):
    for repeat in range(repeats):
        for row in rows:
            row["rollouts"].append([])
        for cap in CAPS:
            check_deadline(deadline)
            actions = [dict(cap=cap,repeat=repeat,reason_ids=[],reason_text="",reason_finish=r["prefix_finish"],
                            reason_seed=sample_seed(r["id"],repeat,cap,"reason"),
                            final_seed=sample_seed(r["id"],repeat,cap,"final"),
                            final_ids=[],final_text="",final_finish=None,suffix_ids=[]) for r in rows]
            active = [i for i,r in enumerate(rows) if r["prefix_finish"]=="length"]
            if cap>128 and active:
                start=time.perf_counter()
                generated=backend.generate_many([(rows[i]["prompt_ids"]+rows[i]["prefix_ids"],cap-128,
                                                   actions[i]["reason_seed"],True) for i in active])
                batch_log.append(dict(stage="continuation",cap=cap,repeat=repeat,n=len(active),wall_s=time.perf_counter()-start))
                for i,g in zip(active,generated,strict=True):
                    require(0<len(g.token_ids)<=cap-128 and g.finish_reason in ("length","think_end","eos"),"Invalid continuation")
                    actions[i].update(reason_ids=g.token_ids,reason_text=g.text,reason_finish=g.finish_reason,reason_engine_s=g.elapsed_s)
            final_order, requests = [], []
            for i,(row,a) in enumerate(zip(rows,actions,strict=True)):
                if cap>128 and row["prefix_finish"]!="length":
                    # Ineligible continuation aliases its STOP outcome and is never a new observation.
                    actions[i]=copy.deepcopy(row["rollouts"][repeat][0]);actions[i]["cap"]=cap
                    actions[i]["aliased_stop"]=True
                    continue
                if a["reason_finish"]=="eos":
                    a.update(final_text=row["prefix_text"]+a["reason_text"],final_finish="prefix_eos")
                    continue
                g=Generation(a["reason_ids"],a["reason_text"],a["reason_finish"],0)
                a["suffix_ids"]=backend.finalization_suffix(g)
                requests.append((row["prompt_ids"]+row["prefix_ids"]+a["reason_ids"]+a["suffix_ids"],FINAL_CAP,a["final_seed"],False))
                final_order.append(i)
            if requests:
                start=time.perf_counter();generated=backend.generate_many(requests)
                batch_log.append(dict(stage="finalization",cap=cap,repeat=repeat,n=len(requests),wall_s=time.perf_counter()-start))
                for i,g in zip(final_order,generated,strict=True):
                    require(0<len(g.token_ids)<=FINAL_CAP and g.finish_reason in ("length","eos"),"Invalid final generation")
                    actions[i].update(final_ids=g.token_ids,final_text=g.text,final_finish=g.finish_reason,final_engine_s=g.elapsed_s)
            for row,a in zip(rows,actions,strict=True):
                a["full_generated_tokens"]=len(row["prefix_ids"])+len(a["reason_ids"])+len(a["final_ids"])
                row["rollouts"][repeat].append(a)
    return rows


def run(output, deadline):
    from voc_baseline.vllm_backend import VLLMBackend
    config=validate_bank()
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    manifest=dict(status="initializing",config=config,registered_sha256=digest(BANK/"manifest.json"),
                  source_commit=Path("SOURCE_COMMIT").read_text().strip(),started_epoch=time.time(),deadline_epoch=deadline,
                  instance_id=os.environ.get("VAST_CONTAINERLABEL","60549247"),fixture_only=False,
                  timing_scope="counterfactual acquisition batches, including all branches; not deployed-policy latency")
    write_json(output/"manifest.json",manifest)
    try:
        backend=VLLMBackend(ModelConfig(id=config["model"],revision=config["revision"],device="cuda",dtype="float16",local_files_only=True),SamplingConfig(**config["sampling"]))
        actual=backend.engine.llm_engine.vllm_config
        require(actual.model_config.enforce_eager and not actual.cache_config.enable_prefix_caching
                and str(actual.compilation_config.cudagraph_mode)=="NONE", "Require identical eager, no-cache execution")
        require(backend.metadata["resolved_revision"]==config["revision"] and not backend.fixture_only,"Changed model")
        extractor=FrozenFeatures()
        manifest.update(status="running",backend=backend.metadata,feature_model=extractor.metadata,load_s=time.perf_counter()-start)
        write_json(output/"manifest.json",manifest)
        model=lock=None
        for role,n in COUNTS.items():
            bank=read_jsonl(BANK/(role+".jsonl"))
            all_rows,all_hidden=[],[]
            with (output/(role+".jsonl")).open("x") as stream, (output/(role+"-seals.jsonl")).open("x") as seals:
                for offset in range(0,n,8):
                    check_deadline(deadline)
                    rows=prefixes(backend,bank[offset:offset+8])
                    hidden,feature_timing=features(extractor,rows)
                    seal=dict(role=role,offset=offset,ids=[r["id"] for r in rows],prefix_sha256=[r["prefix_sha256"] for r in rows],
                              feature_timing=feature_timing,hidden_sha256=hidden_hash(hidden),sealed_epoch=time.time())
                    if role=="evaluation":
                        require(model is not None and lock is not None and digest(output/"validation-lock.json")==manifest["validation_lock_sha256"],"Evaluation before validation lock")
                        seal.update(decisions=decisions(model,rows,hidden),model_sha256=digest(output/"model.json"),
                                    validation_lock_sha256=manifest["validation_lock_sha256"])
                    seals.write(json.dumps(seal)+"\n");seals.flush();os.fsync(seals.fileno())
                    batch_log=[]
                    outcomes_started=time.time()
                    for r in rows:r["outcomes_started_epoch"]=outcomes_started
                    collect_actions(backend,rows,REPEATS[role],deadline,batch_log)
                    for r in rows:
                        stream.write(json.dumps(r)+"\n")
                    stream.flush();os.fsync(stream.fileno())
                    all_rows.extend(rows);all_hidden.extend(hidden)
                    np.save(output/(role+"-hidden.npy"),np.asarray(all_hidden,dtype=np.float32))
                    with (output/"batch-timings.jsonl").open("a") as timing:
                        for event in batch_log:
                            timing.write(json.dumps(dict(role=role,offset=offset,**event))+"\n")
                    progress=dict(role=role,questions=len(all_rows),total=n,elapsed_s=time.perf_counter()-start)
                    write_json(output/"progress.json",progress);print(json.dumps(progress),flush=True)
                hidden=np.asarray(all_hidden)
                if role=="train":
                    model=fit_models(all_rows,hidden,{r["id"]:r["answer"] for r in bank})
                    write_json(output/"model.json",model)
                    manifest["model_sha256"]=digest(output/"model.json")
                elif role=="validation":
                    lock=select_validation(model,all_rows,hidden,{r["id"]:r["answer"] for r in bank})
                    write_json(output/"validation-lock.json",lock)
                    manifest.update(validation_lock_sha256=digest(output/"validation-lock.json"),validation_lock_epoch=time.time())
                manifest[role+"_sha256"]=digest(output/(role+".jsonl"))
                manifest[role+"_hidden_sha256"]=digest(output/(role+"-hidden.npy"))
                manifest[role+"_seals_sha256"]=digest(output/(role+"-seals.jsonl"))
                write_json(output/"manifest.json",manifest)
        manifest["status"]="complete"
    except BaseException as exc:
        manifest.update(status="interrupted",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest.update(total_s=time.perf_counter()-start,finished_epoch=time.time())
        write_json(output/"manifest.json",manifest)
    return manifest


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);p.add_argument("--deadline-epoch",type=float,required=True)
    a=p.parse_args();run(a.output,a.deadline_epoch)
