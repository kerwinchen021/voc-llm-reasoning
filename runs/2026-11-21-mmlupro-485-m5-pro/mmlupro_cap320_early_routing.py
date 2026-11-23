"""Test stopping at a physically recorded 320-token answer checkpoint."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from mmlupro_cap512_joint_routing import decision_features
from mmlupro_cap_action_budget_floor import compare
from mmlupro_draft_action_audit import stage_replay
from mmlupro_initial_cap_checkpoint import FRONTIER, checked_batch, controls, native_state, reconcile
from mmlupro_mixed_action_headroom import ACTIONS, data_477
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-cap320-early-routing-development"
STOP = "fixed_320"


def load_checkpoint(root, keys):
    sources,questions,seeds,batches = controls(root,"477")
    verified = read(root/FRONTIER/"AUDIT.json")
    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    states = {}
    for name,ids,seed,short,*_ in batches:
        arm = checked_batch(root/FRONTIER/"batches"/name,verified["batches"][name])["arms"]["320"]
        fold = sha256(("draft-action-v1|"+name.split("-",1)[0]).encode()).digest()[0]%5
        raw = arm["rows"]
        capped = [(row["answer"] or {}).get("finish_reason")=="length" for row in raw]
        fraction = sum(capped)/len(capped)
        for qid,a,b,actual,at_cap in zip(ids,raw,short["rows"],reconcile(arm,tokenizer),capped,strict=True):
            key = (qid,seed)
            assert key==(a["id"],a["seed"])==(b["id"],b["seed"]) and key not in states
            assert native_state(a)==native_state(b)
            x,y = a["answer"],b["answer"]
            assert (x is None)==(y is None)
            if x is not None:
                assert x["token_ids"]==y["token_ids"][:len(x["token_ids"])]
                if at_cap:
                    assert len(x["token_ids"])==320
                else:
                    assert x["token_ids"]==y["token_ids"] and x["finish_reason"]==y["finish_reason"]
            design,_ = decision_features(questions[qid],{"answer":x},True)
            states[key] = (actual, at_cap, fold, design, fraction)
    assert states.keys()==set(keys) and len(states)==954
    result,capped,folds,features,fractions = zip(*(states[key] for key in keys),strict=True)
    return sources,seeds,*map(np.asarray,(result,capped,folds,features,fractions))


def continuation_plans(ledger, available, stopped, capped):
    early = ACTIONS.index("readout_384")
    early_fallback = ACTIONS.index("end_with_384_recovery")
    late = ACTIONS.index("raw_readout_0")
    assert np.all(~available[:,early] | capped)
    raw_512 = np.where(available[:,late,None],ledger[:,late],ledger[:,0])
    earlier = np.where(available[:,early,None],ledger[:,early],ledger[:,early_fallback])
    names = [STOP,"use_384_readout_when_capped","use_512_readout_when_capped"]
    menu = [stopped,earlier,raw_512]
    for action in ("readout_112","readout_224","long_readout_512"):
        i = ACTIONS.index(action)
        menu.append(np.where(available[:,i,None],ledger[:,i],raw_512))
        names.append(action+"_when_capped")
    records = np.stack(menu,axis=1)
    choices = np.column_stack((np.ones(len(capped),dtype=bool),
                                np.repeat(capped[:,None],len(names)-1,axis=1)))
    return names,records,choices


def run(root):
    sources,keys,ledger,available,original,seeds = data_477(root)
    checked,seed_values,stopped,capped,folds,features,pressure = load_checkpoint(root,keys)
    sources.update(checked)
    assert np.isfinite(features).all()
    by_question = dict(zip((qid for qid,_ in keys),folds,strict=True))
    assert all(fold==by_question[qid] for (qid,_),fold in zip(keys,folds,strict=True))
    names,records,choices = continuation_plans(ledger,available,stopped,capped)
    short = available & np.array([not a.startswith("long_") for a in ACTIONS])
    lower_spend = compare(np.column_stack((ledger,stopped[:,None])),np.column_stack((short,capped)),
                          (*ACTIONS,STOP),original,seeds)
    compared = compare(ledger,short,ACTIONS,original,seeds)
    design = dict(raw_320=features,raw_320_with_batch_fraction=np.c_[features,pressure])
    fit = {}
    for limit,size in ((224,len(names)-1),(512,len(names))):
        fit[limit] = stage_replay(names[:size],design,records[:,:size,0],records[:,:size,1],
            records[:,:size,2],choices[:,:size],original,folds,seeds,study_seeds=seed_values)
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    staged = folder/"AUDIT.next"
    staged.write_text(json.dumps(dict(states=len(keys),sources=sources,runner=portable_voc.hash_file(Path(__file__)),
        route_runner=portable_voc.hash_file(Path(stage_replay.__code__.co_filename)),
        capped_by_seed={s:int(capped[seeds==s].sum()) for s in seed_values}, fit=fit,
        short_menu_oracle_without_320=compared,short_menu_oracle_with_320=lower_spend,
        scope="Exposed 477 development data. At 320 the model can stop or commit to a later fixed plan. "
        "A plan checks its own cap only when reached and retains the natural completion otherwise. "
        "All selected costs refer to measured components on exactly matched token prefixes. "
        "No new inference or adaptive timing."),indent=2)+"\n")
    staged.replace(folder/"AUDIT.json")
    print(json.dumps({limit:{name:v["by_seed"] for name,v in result["nested"].items()}
                      for limit,result in fit.items()},indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]))
