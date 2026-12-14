"""At identical saved early states, execute the full action defined by Original70."""
from collections import Counter
from pathlib import Path
from time import perf_counter
import sys
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG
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
    from stochastic_voc import verify_tail_online as native
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger
    ds=root/"arc-author-train-numeric-development";gate=root/"native-thinking-end-development";orig=root/"arc-short-vote-development"
    out=root/"arc-original-action-at-gate";out.mkdir(exist_ok=True);batches=out/"batches";batches.mkdir(exist_ok=True)
    previous=read(gate/"AUDIT.json");control=read(orig/"AUDIT.json")
    q,plan,_,_,binding=inputs(root,model)
    assert q.sha256==read(orig/"REGISTRATION.json")["q"] and binding["files"]==read(gate/"CALIBRATION.json")["model"]
    reg=out/"REGISTRATION.json"
    seal=dict(runner_sha256=portable_voc.hash_file(Path(__file__)),q=q.sha256,gate=portable_voc.hash_file(gate/"AUDIT.json"),
              original=portable_voc.hash_file(orig/"AUDIT.json"),source=portable_voc.hash_file(ds/"AUDIT.json"),
              design="Replace the immediate numerical readout on the saved end-gate state by the exact Original70 eligible action and original backend execution of that action. Original action-derived seeds, cost and grading. Charge the measured prefix exactly once, then all original action requests. No previous readout charged or used.")
    if reg.exists():assert read(reg)==seal
    else:atomic(reg,seal)
    backend,_,_=v60.gate.backend_for(REG,plan)
    summaries={};hashes={}
    for panel,dsrow in read(ds/"AUDIT.json")["panels"].items():
        roster=ds/dsrow["file"];assert portable_voc.hash_file(roster)==dsrow["roster_sha256"]
        bank={p.id:p for p in load_problems(DataConfig(source="jsonl",split="train",partition="all",limit=None,path=str(roster)))[0]}
        summaries[panel]={}
        for name,h in sorted(previous["receipts"].items()):
            if not name.startswith(panel+"-"):continue
            before=checked_batch(gate/"batches"/name,h)
            ref=checked_batch(orig/"batches"/name,control["receipts"][name])["arms"]["original70"]
            states=[State.from_dict(r["state"]) for r in before["rows"]]
            f=batches/name
            if not f.exists():
                clock=perf_counter();specs={}
                for i,st in enumerate(states):
                    action=q.predict(st,eligible(st,512,4096))[0]
                    specs[i]=(st,action,derived_seed(st.prefix_seed,st.id,native.JOB+"-original"),bank[st.problem_id])
                meter=RequestLedger(backend);raw=native.original_actions(meter,specs)
                elapsed=perf_counter()-clock
                rows=[]
                for i,st in enumerate(states):
                    o=raw[i]
                    assert o["action"]==specs[i][1] and o["cost"]["complete"]
                    rows.append(dict(id=st.problem_id,seed=st.prefix_seed,action=o["action"],raw=o,correct=int(o["correct"]),
                                     generated=len(st.reasoning)+o["cost"]["generated_tokens"],
                                     submitted=len(st.prompt)+o["cost"]["input_tokens_submitted"]))
                assert meter.generated==sum(r["raw"]["cost"]["generated_tokens"] for r in rows)
                assert meter.submitted==sum(r["raw"]["cost"]["input_tokens_submitted"] for r in rows)
                atomic(f,dict(rows=rows,seconds=elapsed,registration=portable_voc.hash_file(reg)))
            record=read(f);hashes[name]=portable_voc.hash_file(f);assert record["registration"]==portable_voc.hash_file(reg)
            s=summaries[panel].setdefault(str(states[0].prefix_seed),Counter())
            for r,prior,c in zip(record["rows"],before["rows"],ref["rows"],strict=True):
                assert r["id"]==prior["id"]==c["problem_id"]
                raw=r["raw"];text=(raw.get("answer") or {}).get("text","")
                assert r["correct"]==int(v60.short.score(bank[r["id"]],text)) and r["generated"]==prior["length"]+raw["cost"]["generated_tokens"]
                s.update(n=1,correct=r["correct"],generated=r["generated"],total=r["generated"]+r["submitted"],readout_correct=prior["correct"],
                         control_correct=int(c["correct"]),control_gen=c["output_tokens"],control_total=c["input_tokens_submitted"]+c["output_tokens"],
                         fixed_readout=int(r["correct"]>prior["correct"]),lost_readout=int(r["correct"]<prior["correct"]))
                s[r["action"]]+=1
            s.update(action_only_seconds=record["seconds"])
    atomic(out/"AUDIT.json",dict(independent=False,by_panel=summaries,receipts=hashes,registration_sha256=portable_voc.hash_file(reg),
        scope="Same observed early states, actual frozen Q actions. Prefixes from prior run. Seconds are additional Q routing and action execution only; no end-to-end wall measurement for this composed policy."))
    print(summaries)


if __name__=="__main__":run(*(Path(x).resolve() for x in sys.argv[1:]))
