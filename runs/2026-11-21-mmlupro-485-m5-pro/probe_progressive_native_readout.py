"""Replay a paid 128-token option readout, then stop, continue to 256, or use Q."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
import sys
from time import perf_counter

from mmlupro_blind_fusion_live import readout, scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG, options
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from probe_first_state_readout import PANELS
from voc_baseline.grading import grade_answer
import portable_voc

MARGINS=(0.,.1,.3,.6,1.,1.6)


def collect(src, parent, backend, short):
    import json
    from voc_controller.state import State
    roster=src/"cohort.jsonl"
    manifest=src/"metal"/"manifest.json"
    assert portable_voc.hash_file(manifest)==parent["manifest_sha256"] and portable_voc.hash_file(roster)==parent["roster_sha256"]
    bank={r["id"]:r for r in map(json.loads,roster.read_text().splitlines())}
    cases={}
    for name,digest in sorted(read(manifest)["receipts"].items()):
        block=checked_batch(src/"metal"/"batches"/name,digest)
        for row in block["arms"]["original70"]["rows"]:
            qid=row["problem_id"];key=f"{qid}/{row['seed']}"
            state=State.from_dict(row["original_state"]);old=parent["cases"][key]
            assert state.problem_id==qid and len(state.reasoning)==old["prefix_generated"]>128
            truncated=state.reasoning[:128]
            state=replace(state,reasoning=truncated,text=backend.tokenizer.decode(list(truncated)),finish_reason="length")
            p=bank[qid];offered=options(p["question"])
            start=perf_counter()
            ctx=short.complete_state_input(backend,state)+backend.encode("\n\nFinal answer: "+r"\boxed{")
            s=readout(backend,scorer_for(backend),ctx,[backend.encode(v+"}") for v in offered],offered)
            seconds=perf_counter()-start
            answer=r"\boxed{"+offered[s["choice"]]+"}"
            cases[key]=dict(s,answer=answer,correct=int(grade_answer(answer,p["answer"],p["grader"]).correct),seconds=seconds)
    assert cases.keys()==parent["cases"].keys()
    return cases


def evaluate(cases,late,first,second):
    by_seed={}
    for k,short in cases.items():
        long=late[k]
        # Prefix forward and the emitted score are both paid. All continued requests
        # charge their resubmitted context. Original70 expenses already include the
        # initial 256-token checkpoint, so add only the extra split-prompt submission.
        gen=short["generated"];sub=short["submitted"]
        if short["margin"]>=first:
            path="read128";hit=short["correct"];gen+=128;sub+=long["prefix_submitted"]
        else:
            sub+=long["prefix_submitted"]+128
            use_late=second is not None
            if use_late:
                gen+=long["generated"];sub+=long["submitted"]
            if use_late and long["margin"]>=second:
                path="read256";hit=long["correct"];gen+=long["prefix_generated"];sub+=long["prefix_submitted"]
            else:
                path="original70";hit=long["original_correct"];gen+=long["original_gen"];sub+=long["original_sub"]
        s=by_seed.setdefault(str(long["seed"]),Counter())
        s.update(n=1,correct=hit,gen=gen,total=gen+sub,control_correct=long["original_correct"],
                 control_gen=long["original_gen"],control_total=long["original_gen"]+long["original_sub"])
        s[path]+=1
    return by_seed


def run(root,model):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    source=root/PANELS[1]/"metal"/"FIRST_STATE_READOUT.json";prior=read(source)
    _,plan,_,_,binding=inputs(root,model);assert binding["files"]==prior["model"]
    backend,_,_=v60.gate.backend_for(REG,plan)
    old=collect(root/PANELS[0],prior["old"],backend,v60.short)
    configs=[(a,b) for a in MARGINS for b in (None,*MARGINS)]
    table=[evaluate(old,prior["old"]["cases"],a,b) for a,b in configs]
    feasible=[i for i,s in enumerate(table) if all(2*r["gen"]<=r["control_gen"] for r in s.values())]
    def key(i):
        s=table[i].values()
        return min(r["correct"]-r["control_correct"] for r in s),sum(r["correct"] for r in s),-sum(r["total"] for r in s)
    picked=max(feasible,key=key)
    fresh=collect(root/PANELS[1],prior["fresh"],backend,v60.short)
    test=evaluate(fresh,prior["fresh"]["cases"],*configs[picked])
    atomic(source.with_name("PROGRESSIVE_READOUT.json"),dict(source_sha256=portable_voc.hash_file(source),model=binding["files"],
        runner_sha256=portable_voc.hash_file(Path(__file__)),selected=configs[picked],train_selected=table[picked],transfer=test,
        configurations=configs,train_metrics=table,old=old,fresh=fresh,independent=False,
        scope="Real readouts of archived paired prefixes at token 128. Transfer rule selected only on prior panel. Continued rows use their archived 256-token paths with one extra full resubmission at the split. Fresh sampling after a split can change outputs; costs and accuracy are trajectory replay, no live end-to-end duration."))
    print(configs[picked],table[picked],test,flush=True)


if __name__=="__main__":run(*(Path(x).resolve() for x in sys.argv[1:]))
