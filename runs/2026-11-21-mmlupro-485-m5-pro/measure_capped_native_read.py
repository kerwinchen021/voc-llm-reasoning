"""Read the actual 16-token prefix of paid source continuations at the registered incremental budget."""
from collections import Counter
from dataclasses import replace
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

import portable_voc
from collect_sciq_word_reviews import bind,register,roster
from measure_native_resume import training_inputs
from mmlupro_blind_fusion_live import readout,scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG,options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_native_entry_dispute_smoke import decide
from voc_baseline.grading import grade_answer
from voc_controller.state import State

LIMIT=16


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    folder,q,plan,model=bind(root);src=folder.parent;prior=folder/"resume64"
    au=read(prior/"AUDIT.json");out=folder/"resume16";out.mkdir(exist_ok=True)
    reg=register(out/"REGISTRATION.json",dict(source=hash_file(prior/"AUDIT.json"),runner=hash_file(Path(__file__)),q=q.sha256,cap=LIMIT,
        rule="One prespecified cap of 16 including restored token, anchored at the previous incremental budget. Use existing source suffix IDs, physically score the terminal numeric readout there. No preliminary numeric read in projected policy, retain two paid letters. Advance to real development execution if pooled source correct improves over early in both seeds."))
    labels={q["id"]:q for q in map(json.loads,(src/"train.jsonl").read_text().splitlines())}
    labels.update({q["id"]:q for q in roster(folder,"training")})
    b=None;receipts={};summary={}
    for name,_,es in training_inputs(src,folder):
        z=checked_batch(prior/name,au["receipts"][name]);path=out/name
        if not path.exists():
            if b is None:b,_,_=v60.gate.backend_for(REG,plan)
            rows={};start=perf_counter()
            for e in es:
                n=e["native"];k=n["id"]
                if not n["forced"]:continue
                action=z["rows"][k];suffix=action["suffix"][:LIMIT-1];s=State.from_dict(n["state"])
                ids=s.reasoning[:-1]+(action["ordinary"],)+tuple(suffix)
                why=action["finish"] if len(suffix)==len(action["suffix"]) else "length"
                end=replace(s,reasoning=ids,text=b.tokenizer.decode(list(ids),skip_special_tokens=True),finish_reason=why)
                values=options(s.question);context=v60.short.complete_state_input(b,end)+b.encode("\n\nFinal answer: "+r"\boxed{")
                ro=readout(b,scorer_for(b),context,[b.encode(v+"}") for v in values],values)
                choice,_=decide(model,dict(length=len(ids),readout=ro),e["entry"])
                gen=e["gen"]-n["readout"]["generated"]+1+len(suffix)+ro["generated"]
                total=gen+(e["total"]-e["gen"])-n["readout"]["submitted"]+action["prefix_submitted"]+ro["submitted"]
                rows[k]=dict(choice=choice,readout=ro,gen=gen,total=total,kept=len(suffix)+1)
            atomic(path,dict(registration=reg,source=au["receipts"][name],rows=rows,seconds=perf_counter()-start))
        got=read(path);assert got["source"]==au["receipts"][name] and got["registration"]==reg
        receipts[name]=hash_file(path)
        for e in es:
            n=e["native"];k=n["id"];q=labels[k];a=got["rows"].get(k)
            assert bool(a)==n["forced"]
            vals=options(q["question"]);hit=lambda i:int(grade_answer(r"\boxed{"+vals[i]+"}",q["answer"],q["grader"]).correct)
            before=hit(e["i"]);after=hit(a["choice"]) if a else before
            sums=summary.setdefault(name.split("-")[0],{}).setdefault(n["seed"],Counter())
            sums.update(n=1,early=before,correct=after,fix=int(after>before),spoil=int(after<before),
                        gen=a["gen"] if a else e["gen"],total=a["total"] if a else e["total"],early_gen=e["gen"],early_total=e["total"])
    eligible=all(sum(group[s]["correct"]-group[s]["early"] for group in summary.values())>0 for s in (103303,103307))
    atomic(out/"AUDIT.json",dict(independent=False,training_only=True,registration=reg,receipts=receipts,source=summary,eligible=eligible,
        scope="Nested prefixes of previously generated source suffixes with physical readout at token 16. Costs for complete candidate are reconstructed; no whole-policy time."))
    print(summary,"eligible",eligible)


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root)
