"""Compare the same physically measured action sets on both exposed development cohorts."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from mmlupro_budget_frontier_routing import reconcile
from mmlupro_cap384_raw_readout import NAME as RAW384, check_receipt, request_budget
from mmlupro_cap512_continuation import READOUT_MARGIN
from mmlupro_cap512_frozen_485_stress import MENU
from mmlupro_cap512_raw_readout import NAME as RAW512, load_raw_panel
from mmlupro_cap512_transfer_routing import ACQUISITION, training_rows
from mmlupro_cap_action_budget_floor import compare, outcomes_384
from mmlupro_initial_cap_checkpoint import checkpoint, checked_batch, controls
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-mixed-action-headroom-development"
EARLY = ("end_with_384_recovery","readout_384","guarded_readout_384")
ACTIONS = (*MENU,*EARLY)


def data_477(root):
    raw = root/RAW512/"ACQUISITION.json"
    sources,_,keys,labels,values,_ = load_raw_panel(root,read(raw))
    assert labels==MENU
    _,_,records,allowed,original,_,seeds = values
    checkpoint_sources,early,additional,enabled = outcomes_384(root,keys,records[:,0])
    assert early==EARLY
    sources.update(checkpoint_sources)
    return sources,keys,np.column_stack((records[:,:len(MENU)],additional)),np.column_stack((
        allowed[:,:len(MENU)],enabled)),original,seeds


def data_485(root):
    sources,questions,seeds,batches = controls(root,"485")
    raw = root/f"{RAW384}-485-development"
    seal = raw/"AUDIT.json"
    measured = read(seal)
    assert measured["registration"]["sources"]==sources
    acquired = root/ACQUISITION
    continuation = read(acquired/"ACQUISITION.json")
    assert measured["batches"].keys()==continuation["batches"].keys()
    status = read(raw/"manifest.json")
    assert (status["states"],status["status"],status["errors"])==(970,"complete",0)
    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    keys,records,allowed,original,observed_seeds = [],[],[],[],[]
    for name,ids,seed,short,long,old in batches:
        raw384 = checked_batch(raw/"batches"/name,measured["batches"][name])
        follow = checked_batch(acquired/"batches"/name,continuation["batches"][name])
        assert raw384["source"]==sha256(json.dumps(short,sort_keys=True).encode()).hexdigest()
        assert (raw384["ids"],raw384["seed"])==(ids,seed)==(follow["ids"],follow["seed"])
        assert follow["short_cap"]==short and follow["base"]==long
        fixed_short = reconcile(short,tokenizer)
        fixed_long = reconcile(long,tokenizer)
        ref = [(row["correct"],row["output_tokens"],row["input_tokens_submitted"]) for row in old["rows"]]
        assert list(np.asarray(ref)[:,1:].sum(axis=0))==[old["generated"],old["submitted"]]
        capped = iter(training_rows(follow,[t[2] for t in fixed_long],tokenizer,questions,()))
        assert len(ids)==len(fixed_short)==len(fixed_long)==len(ref)
        for i,qid in enumerate(ids):
            key = (qid,seed)
            assert key==(short["rows"][i]["id"],short["rows"][i]["seed"])
            assert key==(long["rows"][i]["id"],long["rows"][i]["seed"])==(old["rows"][i]["problem_id"],old["rows"][i]["seed"])
            prefix = fixed_long[i]
            terminal = fixed_short[i]
            direct = guarded = terminal
            eligible_early = checkpoint(short["rows"][i],long["rows"][i])
            eligible_late = follow["readouts"][i] is not None
            assert not eligible_late or eligible_early
            assert (raw384["rows"][i] is not None)==eligible_early
            late = [prefix]*len(MENU)
            if eligible_late:
                _,late = next(capped)
                assert tuple(late[0])==prefix
            if eligible_early:
                evidence = raw384["rows"][i]
                check_receipt(evidence,request_budget(short["rows"][i],questions[qid],tokenizer),questions[qid])
                direct = (evidence["correct"],evidence["base_out"]+evidence["generated"],
                         evidence["base_in"]+evidence["submitted"])
                guarded = direct if evidence["margin"]>=READOUT_MARGIN else (
                    terminal[0],terminal[1]+evidence["generated"],terminal[2]+evidence["submitted"])
            else:
                assert terminal==prefix
            keys.append(key)
            records.append((*late,terminal,direct,guarded))
            allowed.append((True,*[eligible_late]*(len(MENU)-1),*[eligible_early]*len(EARLY)))
            original.append((ref[i][0],ref[i][1],ref[i][1]+ref[i][2]))
            observed_seeds.append(seed)
        assert next(capped,None) is None
    assert len(keys)==970 and set(keys)=={(qid,seed) for qid in questions for seed in seeds}
    sources[str(seal.relative_to(root))] = portable_voc.hash_file(seal)
    return sources,tuple(keys),*map(np.asarray,(records,allowed,original,observed_seeds))


def restrict(allowed, names):
    return allowed & np.asarray([name in names for name in ACTIONS])


def summarize_panel(ledger,eligible,original,seeds):
    i384 = ACTIONS.index("readout_384")
    i512 = ACTIONS.index("raw_readout_0")
    fixed_readout = {}
    n = np.arange(len(ledger))
    picks = {
        "readout_384":np.where(eligible[:,i384],i384,0),
        "readout_512":np.where(eligible[:,i512],i512,0),
    }
    for name,choice in picks.items():
        chosen = ledger[n,choice]
        fixed_readout[name] = {}
        for seed in sorted(set(seeds)):
            member = seeds==seed
            correct,generated,submitted = map(int,chosen[member].sum(axis=0))
            ref_correct,ref_generated,ref_total = map(int,original[member].sum(axis=0))
            questions = int(member.sum())
            fixed_readout[name][int(seed)] = dict(n=questions,correct=correct,
                accuracy_delta_pp=100*(correct-ref_correct)/questions,
                generated_saving_pct=100*(1-generated/ref_generated),
                total_saving_pct=100*(1-(generated+submitted)/ref_total))
    base = ("fixed_512",*MENU[-2:],*EARLY)
    limits = {
        "no_added_continuation":base,
        "at_most_112_added_tokens":(*base,*(x for x in MENU if x.endswith("_112"))),
        "at_most_224_added_tokens":(*base,*(x for x in MENU if x.endswith(("_112","_224")))),
        "all_measured_continuations":ACTIONS,
    }
    results = {name:compare(ledger,restrict(eligible,moves),ACTIONS,original,seeds)
               for name,moves in limits.items()}
    for seed in set(seeds):
        for metric in ("generated","total"):
            prior = None
            for outcome in results.values():
                arm = outcome[int(seed)][metric]
                if not arm["feasible"]:
                    assert prior is None
                    continue
                cost = arm["generated"]+(arm["submitted"] if metric=="total" else 0)
                assert prior is None or cost<=prior
                prior = cost
    return dict(fixed_readout=fixed_readout,hindsight=results)


def run(root):
    panels,roster = {},set()
    for name,load in (("477",data_477),("485",data_485)):
        sources,keys,ledger,eligible,original,seeds = load(root)
        ids = {qid for qid,_ in keys}
        assert len(ids)==int(name) and len(keys)==2*len(ids) and roster.isdisjoint(ids)
        roster.update(ids)
        assert ledger.shape==(len(keys),len(ACTIONS),3) and eligible.shape==ledger.shape[:2]
        assert eligible[:,0].all()
        panels[name] = dict(states=len(keys),sources=sources,**summarize_panel(ledger,eligible,original,seeds))
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    staged = folder/"AUDIT.next"
    staged.write_text(json.dumps(dict(states=sum(panel["states"] for panel in panels.values()),actions=ACTIONS,
        panels=panels,runner_sha256=portable_voc.hash_file(Path(__file__)),
        scope="Both previously exposed cohorts. The shared menu omits independent uncapped retries "
        "because those additional receipts are unavailable on 485. Hindsight limits know the true "
        "outcome of every action and find the minimum spend at the exact per-seed accuracy floor. "
        "Fixed direct-readout entries use the measured combination on each row. No model inference, "
        "candidate fitting, independent assessment or adaptive timing is done here."),indent=2)+"\n")
    staged.replace(folder/"AUDIT.json")
    print(json.dumps({name:{tag:{seed:(row["generated"]["feasible"],row["generated"].get("generated_saving_pct"),
                                     row["generated"]["max_correct"]) for seed,row in rows.items()}
                            for tag,rows in report["hindsight"].items()} for name,report in panels.items()},indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
