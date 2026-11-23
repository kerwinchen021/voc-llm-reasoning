"""Compare a short natural finalization with immediate option scoring at the same state."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
import sys
from time import perf_counter

from mmlupro_blind_fusion_live import scorer_for,readout
from mmlupro_bounded_correction import proposal
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG,options
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
from voc_baseline.inference import derived_seed
from voc_controller.state import State,eligible
import portable_voc


def run(root,model):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    data_dir=root/"arc-author-train-numeric-development";src=root/"native-thinking-end-development";out=root/"arc-short-final-development"
    out.mkdir(exist_ok=True);batches=out/"batches";batches.mkdir(exist_ok=True)
    primary=root/"arc-short-vote-development";controls=read(primary/"AUDIT.json")
    gate=read(src/"AUDIT.json");reg=out/"REGISTRATION.json"
    seal=dict(runner_sha256=portable_voc.hash_file(Path(__file__)),gate_sha256=portable_voc.hash_file(src/"AUDIT.json"),
              reference_sha256=portable_voc.hash_file(primary/"AUDIT.json"),cap=48,temp=0.,development=True,
              design="At the identical saved native checkpoint, request up to 48 natural answer tokens with a concise finalization cue. Accept a valid boxed listed value, otherwise score options with those generated tokens. Charge native prefix plus every subsequent request. No initial numeric readout in this alternative.")
    if reg.exists():assert read(reg)==seal
    else:atomic(reg,seal)
    router,plan,_,_,binding=inputs(root,model);assert binding["files"]==read(src/"CALIBRATION.json")["model"]
    backend,_,_=v60.gate.backend_for(REG,plan);score=scorer_for(backend);opts=replace(backend.sampling,temperature=0.)
    summaries={};hashes={};q_outcomes=Counter()
    for group,ds in read(data_dir/"AUDIT.json")["panels"].items():
        f=data_dir/ds["file"];assert portable_voc.hash_file(f)==ds["roster_sha256"]
        problems,_=load_problems(DataConfig(source="jsonl",split="train",partition="all",limit=None,path=str(f)))
        bank={p.id:p for p in problems};summaries[group]={}
        for name,digest in sorted(gate["receipts"].items()):
            if not name.startswith(group+"-"):continue
            prior=checked_batch(src/"batches"/name,digest)
            control=checked_batch(primary/"batches"/name,controls["receipts"][name])["arms"]["original70"]
            st=[State.from_dict(r["state"]) for r in prior["rows"]];path=batches/name
            if not path.exists():
                clock=perf_counter()
                requests=[(v60.short.complete_state_input(backend,s)+backend.encode("Give only the final numerical answer in "+r"\boxed{}"+".\n"),
                           48,derived_seed(s.prefix_seed,s.problem_id,"arc-final-48"),opts) for s in st]
                draws=backend.generate_to_box(requests);new=[]
                for s,req,draw in zip(st,requests,draws,strict=True):
                    p=bank[s.problem_id];values=options(p.question);v=proposal(v60.short.complete_box(draw.text) or "",values);r=None
                    if v is None:
                        tail=draw.token_ids[:-1] if draw.finish_reason=="eos" else draw.token_ids
                        ctx=req[0]+tail+backend.encode("\nFinal answer: "+r"\boxed{")
                        r=readout(backend,score,ctx,[backend.encode(val+"}") for val in values],values);v=values[r["choice"]]
                    new.append(dict(id=p.id,seed=s.prefix_seed,answer=r"\boxed{"+v+"}",draft=draw.text,draft_ids=draw.token_ids,
                                    prompt_length=len(req[0]),readout=r,
                                    gen=len(s.reasoning)+len(draw.token_ids)+(r["generated"] if r else 0),
                                    sub=len(s.prompt)+len(req[0])+(r["submitted"] if r else 0)))
                atomic(path,dict(rows=new,seconds=perf_counter()-clock,registration=portable_voc.hash_file(reg)))
            block=read(path);assert block["registration"]==portable_voc.hash_file(reg);hashes[name]=portable_voc.hash_file(path)
            seed=str(st[0].prefix_seed);s=summaries[group].setdefault(seed,Counter())
            for r,orig,c,state in zip(block["rows"],prior["rows"],control["rows"],st,strict=True):
                assert r["id"]==orig["id"]==c["problem_id"]==state.problem_id and r["seed"]==state.prefix_seed
                assert len(r["draft_ids"])<=seal["cap"] and len(state.reasoning)==orig["length"]
                if orig["forced"]:
                    before=state.reasoning[:-1]
                    state=replace(state,reasoning=before,text=backend.tokenizer.decode(list(before),skip_special_tokens=True),finish_reason="length")
                action=router.predict(state,eligible(state,512,4096))[0]
                q_outcomes[f"{action}/readout_correct_{orig['correct']}"]+=1
                hit=int(v60.short.score(bank[r["id"]],r["answer"]))
                s.update(n=1,correct=hit,gen=r["gen"],total=r["gen"]+r["sub"],previous_correct=orig["correct"],
                         fixes=int(hit>orig["correct"]),losses=int(hit<orig["correct"]),valid_direct=int(r["readout"] is None),
                         control_correct=c["correct"],control_gen=c["output_tokens"],control_total=c["output_tokens"]+c["input_tokens_submitted"])
            s.update(finalization_seconds=block["seconds"])
    atomic(out/"AUDIT.json",dict(independent=False,by_panel=summaries,receipts=hashes,registration_sha256=portable_voc.hash_file(reg),
          q_action_before_stopping=q_outcomes,scope="Teacher-forced reuse of measured native gate states; actual new final drafts and option reads. Composite policy end-to-end time unmeasured. Q inspected before artificial end insertion, without grading information."))
    print(summaries,q_outcomes)


if __name__=="__main__":run(*(Path(x).resolve() for x in sys.argv[1:]))
