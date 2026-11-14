"""Instrument pinned DEER Qwen3 code without rewriting its stopping algorithm.

The matched variant shares the local prompt, engine, sampling profile, and
complete-answer allowance. Probe defaults and the upstream confidence function
are retained and recorded explicitly. This is a documented adaptation, not a
claim to reproduce the original large-model benchmark numbers.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import redirect_stdout, redirect_stderr
import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace

from scripts.audit_compare_study import digest, require
from scripts.repeated_pilot_design import FINAL_CAP
from scripts.run_repeated_pilot import check_deadline
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import read_jsonl, write_json

UPSTREAM=Path(__file__).resolve().parents[1]/"third_party/deer"
PIN="c9dd19fbffa27f841cfe47502d015b63811b4d1b"


def verified_source():
    provenance=json.loads((UPSTREAM/"PROVENANCE.json").read_text())
    require(provenance["commit"]==PIN and provenance["source_modified"] is False,"Changed DEER source registration")
    for filename,sha in provenance["files"].items():
        require(digest(UPSTREAM/filename)==sha,"Changed upstream DEER source")
    return provenance


def phase_of(parameters):
    if parameters.logprobs is not None:return "trial_answer"
    return "reasoning" if "</think>" in (parameters.stop or []) else "final_answer"


def logprob_record(entries):
    if entries is None:return None
    # Preserve order: upstream reads the first and last dictionary entries.
    return [[dict(token_id=int(token),logprob=float(value.logprob),
                  rank=value.rank,decoded_token=value.decoded_token)
             for token,value in entry.items()] if entry else [] for entry in entries]


class TokenizerView:
    def __init__(self,backend,bank,mode):
        self.original=backend.tokenizer
        self.mode=mode
        self.questions={q["question"]:q["id"] for q in bank}
        self.initial_prompts={}
        self.matched={}
        if mode=="matched":
            for q in bank:
                ids=backend.prepare(q["question"])
                prompt=self.original.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                require(self.original.encode(prompt,add_special_tokens=False)==ids,"Initial prompt is not token-roundtrip exact")
                self.matched[q["question"]]=prompt

    def __getattr__(self,name):return getattr(self.original,name)

    def apply_chat_template(self,messages,**kwargs):
        question=messages[-1]["content"]
        require(question in self.questions,"Unregistered upstream question")
        prompt=self.matched[question] if self.mode=="matched" else self.original.apply_chat_template(messages,**kwargs)
        require(isinstance(prompt,str),"Expected upstream string prompt")
        require(prompt not in self.initial_prompts or self.initial_prompts[prompt]==self.questions[question],"Ambiguous prompt")
        self.initial_prompts[prompt]=self.questions[question]
        return prompt


class TracedEngine:
    def __init__(self,backend,tokenizer,stream,mode,repeat,deadline):
        self.backend=backend;self.tokenizer=tokenizer;self.stream=stream
        self.mode=mode;self.repeat=repeat;self.deadline=deadline
        self.calls=defaultdict(int);self.records=[];self.batch_id=0

    def identify(self,prompt):
        matches=[qid for initial,qid in self.tokenizer.initial_prompts.items() if prompt.startswith(initial)]
        require(len(matches)==1,"Cannot uniquely attribute generated tokens to a question")
        return matches[0]

    def generate(self,prompts,parameters,use_tqdm=False):
        check_deadline(self.deadline)
        require(not self.backend.fixture_only,"External measurements require a real backend")
        pp=parameters if isinstance(parameters,list) else [parameters]*len(prompts)
        require(len(pp)==len(prompts),"Wrong parameter batch")
        adjusted=[];request_info=[]
        for prompt,p in zip(prompts,pp,strict=True):
            p=copy.deepcopy(p)
            warmup=prompt=="Hello, world!"
            qid="__warmup__" if warmup else self.identify(prompt)
            phase="warmup" if warmup else phase_of(p)
            step=self.calls[qid,phase];self.calls[qid,phase]+=1
            p.seed=derived_seed(20261114,qid,f"deer:{self.mode}:{self.repeat}:{phase}:{step}")
            if phase=="final_answer":p.max_tokens=min(p.max_tokens,FINAL_CAP)
            if self.mode=="matched" and phase in ("reasoning","final_answer"):
                p.temperature=self.backend.sampling.temperature
                p.top_p=self.backend.sampling.top_p;p.top_k=self.backend.sampling.top_k
            # Trial-answer defaults intentionally remain those of pinned upstream.
            ids=self.backend.tokenizer.encode(prompt,add_special_tokens=False)
            require(len(ids)+p.max_tokens<=self.backend.context_limit,"DEER request exceeds controlled context")
            request_info.append(dict(id=qid,phase=phase,step=step,input_ids=ids,
                                     seed=p.seed,max_tokens=p.max_tokens,temperature=p.temperature,
                                     top_p=p.top_p,top_k=p.top_k,stop=p.stop,logprobs=p.logprobs,
                                     include_stop_str_in_output=p.include_stop_str_in_output))
            adjusted.append(p)
        start_epoch=time.time();start=time.perf_counter()
        output=self.backend.engine.generate(prompts,adjusted,use_tqdm=False)
        wall=time.perf_counter()-start
        require(len(output)==len(prompts),"Incomplete upstream engine batch")
        for request,result in zip(request_info,output,strict=True):
            require(list(result.prompt_token_ids)==request["input_ids"],"Engine changed DEER prompt attribution")
            require(len(result.outputs)==1,"Expected one upstream completion")
            completion=result.outputs[0];ids=list(completion.token_ids)
            require(len(ids)<=request["max_tokens"],"DEER engine exceeded request cap")
            record=dict(**request,batch_id=self.batch_id,batch_wall_s=wall,start_epoch=start_epoch,
                        output_ids=ids,output_text=completion.text,finish_reason=completion.finish_reason,
                        stop_reason=completion.stop_reason,logprob_values=logprob_record(completion.logprobs))
            self.stream.write(json.dumps(record)+"\n");self.records.append(record)
        self.stream.flush();os.fsync(self.stream.fileno());self.batch_id+=1
        return output


def summarize_tokens(records,question_ids):
    summaries={qid:dict(reasoning_tokens=0,trial_answer_tokens=0,final_answer_tokens=0,
                        input_tokens=0,requests=0,final_truncated=False) for qid in question_ids}
    warmup_tokens=0
    for r in records:
        if r["phase"]=="warmup":warmup_tokens+=len(r["output_ids"]);continue
        require(r["id"] in summaries,"Unknown question in cost trace")
        item=summaries[r["id"]]
        item[r["phase"]+"_tokens"]+=len(r["output_ids"])
        item["input_tokens"]+=len(r["input_ids"]);item["requests"]+=1
        if r["phase"]=="final_answer" and r["finish_reason"]=="length":item["final_truncated"]=True
    for item in summaries.values():
        item["full_generated_tokens"]=sum(item[k] for k in ("reasoning_tokens","trial_answer_tokens","final_answer_tokens"))
    return summaries,warmup_tokens


def final_answers(records,question_ids):
    """Keep scoring separate from discarded probes and the reasoning history."""
    answers={qid:[] for qid in question_ids}
    for record in records:
        if record["phase"]=="final_answer":
            require(record["id"] in answers,"Unknown final-answer question")
            answers[record["id"]].append(record["output_text"])
    require(all(len(value)<=1 for value in answers.values()),"Unexpected answer-forcing invocation")
    return {qid:value[0] if value else "" for qid,value in answers.items()}


def run_deer(backend,bank,output,*,cap=384,threshold=.95,repeat=0,mode="matched",deadline=float("inf")):
    require(mode in ("matched","native_prompt"),"Unknown DEER adaptation")
    require(cap>50 and 0<threshold<1 and repeat>=0,"Invalid external control settings")
    require(bank and len({q["question"] for q in bank})==len(bank) and len({q["id"] for q in bank})==len(bank),"Ambiguous bank")
    require(not backend.fixture_only,"Refuse fixture external-method evidence")
    require(backend.metadata.get("backend")=="vllm" and backend.metadata.get("device")=="cuda",
            "External measurements require the controlled CUDA engine")
    provenance=verified_source();output=Path(output);output.mkdir(parents=True,exist_ok=False)
    (output/"input/gsm8k").mkdir(parents=True)
    # Upstream carries an answer field into outputs but never uses it to decide.
    # Supply a blank placeholder, including when the caller has validation labels.
    with (output/"input/gsm8k/test.jsonl").open("w") as f:
        for q in bank:f.write(json.dumps(dict(problem=q["question"],answer=""))+"\n")
    manifest=dict(status="initializing",fixture_only=False,method="DEER-Qwen3",mode=mode,
                  upstream=provenance,backend=backend.metadata,ids=[q["id"] for q in bank],
                  input_sha256=digest(output/"input/gsm8k/test.jsonl"),cap=cap,threshold=threshold,
                  repeat=repeat,final_allowance=FINAL_CAP,started_epoch=time.time(),
                  adaptation="Controlled eager engine; independent deterministic request seeds; final cap 4096. Matched mode additionally shares prompt and main decoding. Upstream transitions, avg2 and trial defaults are retained.",
                  timing_scope="Physical end-to-end external controller invocation; includes trial calls, excludes model initialization; log warmup separately")
    write_json(output/"manifest.json",manifest)
    source=UPSTREAM/"vllm-deer-qwen3.py"
    spec=importlib.util.spec_from_file_location("deer_qwen3_pinned",source)
    module=importlib.util.module_from_spec(spec)
    start=time.perf_counter()
    try:
        spec.loader.exec_module(module)
        tokenizer=TokenizerView(backend,bank,mode)
        ratio=math.nextafter(cap/(cap+FINAL_CAP),math.inf)
        require(int((cap+FINAL_CAP)*ratio)==cap,"Inexact upstream thinking cap")
        args=SimpleNamespace(model_name_or_path="controlled-qwen3",dataset_dir=str(output/"input"),dtype="float16",
                             model_context_len=backend.context_limit,gpu_memory_utilization=.75,trust_remote_code=False,
                             run_time=repeat+1,no_thinking=0,rep=0,points=1,af=0,max_judge_steps=10,policy="avg2",
                             threshold=threshold,max_len=cap+FINAL_CAP,dataset="gsm8k",output_path=str(output/"native"),
                             think_ratio=ratio,batch_size=8,temperature=.6,top_p=.95,prob_check_max_tokens=20)
        module.parse_args=lambda:args
        module.AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a,**k:tokenizer)
        os.environ.setdefault("CUDA_VISIBLE_DEVICES","0")
        with (output/"engine-trace.jsonl").open("x") as trace, (output/"upstream.log").open("x") as logs:
            engine=TracedEngine(backend,tokenizer,trace,mode,repeat,deadline)
            module.LLM=lambda **kwargs:engine
            with redirect_stdout(logs),redirect_stderr(logs):module.main()
        files=list((output/"native").rglob("*.jsonl"));require(len(files)==1,"Ambiguous DEER output")
        rows=read_jsonl(files[0]);require(len(rows)==len(bank),"DEER omitted attempted questions")
        by_question={r["question"]:r for r in rows};require(set(by_question)=={q["question"] for q in bank},"DEER changed roster")
        costs,warmup=summarize_tokens(engine.records,[q["id"] for q in bank])
        answers=final_answers(engine.records,[q["id"] for q in bank])
        with (output/"records.jsonl").open("x") as f:
            for q in bank:
                original=by_question[q["question"]]
                f.write(json.dumps(dict(id=q["id"],question=q["question"],repeat=repeat,
                                       completed=all(k in original for k in ("high_prob","regular_end")),
                                       final_text=answers[q["id"]],
                                       response=original["generated_responses"][0],cost=costs[q["id"]],
                                       upstream_flags={k:v for k,v in original.items() if k not in ("question","gold_answer","generated_responses")}))+"\n")
        manifest.update(status="complete",warmup_generated_tokens=warmup,
                        records_sha256=digest(output/"records.jsonl"),trace_sha256=digest(output/"engine-trace.jsonl"))
    except BaseException as exc:
        manifest.update(status="interrupted",error=f"{type(exc).__name__}: {exc}");raise
    finally:
        manifest.update(wall_s=time.perf_counter()-start,finished_epoch=time.time())
        write_json(output/"manifest.json",manifest)
    return manifest
