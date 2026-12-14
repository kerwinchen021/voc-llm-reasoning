"""Replay the ordinary frozen-Q STOP finalization at bounded token caps."""
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
import sys

from tokenizers import Tokenizer

from mmlupro_blind_option_vectors import atomic
from mmlupro_bounded_correction import proposal
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
import portable_voc
from portable_voc import hash_file
from run_short_draft_repair import prepare
from voc_baseline.grading import grade_answer


CAPS=(32,64,128,256,512,4096)


def first_box(ids,tokenizer,offered,short):
    # The first completed numeric box is the same acceptance convention as short_path.
    text=tokenizer.decode(ids,skip_special_tokens=True)
    value=proposal(short.complete_box(text) or "",offered)
    if value is None:return None,None
    lo,hi=1,len(ids)
    while lo<hi:
        mid=(lo+hi)//2
        if short.complete_box(tokenizer.decode(ids[:mid],skip_special_tokens=True)) is None:lo=mid+1
        else:hi=mid
    assert proposal(short.complete_box(tokenizer.decode(ids[:lo],skip_special_tokens=True)),offered)==value
    return lo,value


def run(root):
    portable_voc.bridge()
    from stochastic_voc import short_path as short
    tokenizer=Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    f=root/"short-option-rotation-development";live=f/"live-complete"
    h=read(live/"AUDIT.json");qroot=root/"arc-original-action-at-gate";qa=read(qroot/"AUDIT.json")
    early=root/"native-thinking-end-development";ea=read(early/"AUDIT.json");groups=prepare(root)[0]["ARC-Challenge"]
    out=defaultdict(Counter);states=[]
    for rel,d in h["receipts"].items():
        file=Path(rel).name
        physical=checked_batch(f/rel,d);tail=checked_batch(qroot/"batches"/file,qa["receipts"][file])
        before=checked_batch(early/"batches"/file,ea["receipts"][file])
        for (q,_,c),r,o,n in zip(groups[file],physical["rows"],tail["rows"],before["rows"],strict=True):
            assert q["id"]==r["id"]==o["id"]==n["id"] and c["seed"]==r["seed"]==o["seed"]==n["seed"]
            assert r["native"]["state"]["reasoning"]==n["state"]["reasoning"]
            grade=lambda v:int(grade_answer(r"\boxed{"+v+"}",q["answer"],q["grader"]).correct)
            base=grade(r["value"]);raw=o["raw"];usable=raw["action"]=="STOP"
            pos=value=None;size=prompt=0
            if usable:
                ids=raw["answer"]["token_ids"];size=len(ids);cost=raw["cost"]
                prompt=len(n["state"]["prompt"])+n["length"]+len(raw["finalization_token_ids"])
                assert cost["complete"] and cost["inference_calls"]==1 and cost["input_tokens_submitted"]==prompt and size==cost["generated_tokens"]
                pos,value=first_box(ids,tokenizer,options(q["question"]),short)
            item=dict(id=q["id"],seed=c["seed"],stop=usable,first_box_pos=pos,correct_if_box=grade(value) if value is not None else None,
                      current=base,current_gen=r["gen"],current_total=r["total"],original=int(c["correct"]),original_gen=c["output_tokens"],
                      original_total=c["output_tokens"]+c["input_tokens_submitted"],arms={})
            for cap in CAPS:
                adopt=pos is not None and pos<=cap
                hit=grade(value) if adopt else base
                added=min(cap,pos if pos is not None else size) if usable else 0
                item["arms"][cap]=[hit,added,added+prompt]
                z=out[f'{cap}/{c["seed"]}']
                z.update(n=1,stop=int(usable),adopt=int(adopt),correct=hit,fix=int(hit>base),spoil=int(hit<base),
                         gen=r["gen"]+added,total=r["total"]+added+prompt,base=base)
            states.append(item)
    diagnostics={}
    for cap in CAPS:
        keyed=defaultdict(dict)
        for r in states:keyed[r["id"]][r["seed"]]=r
        common=[]
        for count in (0,1,2):
            for keys in combinations(sorted(keyed),count):
                values=[]
                for s in (103303,103307):
                    group=[v[s] for v in keyed.values()];base=sum(r["current"] for r in group);gen=sum(r["current_gen"] for r in group)
                    for k in keys:
                        r=keyed[k][s];hit,add,_=r["arms"][cap];base+=hit-r["current"];gen+=add
                    if base<=sum(r["original"] for r in group) or 2*gen>sum(r["original_gen"] for r in group):break
                    values.append([base,gen])
                if len(values)==2:common.append((keys,values))
            if common:break
        diagnostics[cap]=dict(minimum_changed_questions=len(common[0][0]) if common else None,
            feasible_sets=len(common),witness=common[0] if common else None)
    atomic(live/"CAPPED_Q_FINAL.json",dict(independent=False,runner=hash_file(Path(__file__)),
         native=hash_file(live/"VERIFIED.json"),tails=hash_file(qroot/"AUDIT.json"),by_seed=out,hindsight=diagnostics,states=states,
         scope="From each identical paid development state, measure first complete offered numeric box in sampled frozen-Q STOP answer. Stop at its completion or cap; on no box retain the existing answer. Other Q actions retain without purchase. Every bounded invocation pays its actual full input and all generated tokens through acceptance or cap. Original raw traces were sampled; truncated policies have not been timed end-to-end. Shared-subset search is label-dependent and only a reachability check."))
    print([(c,[(out[f'{c}/{s}']['fix'],out[f'{c}/{s}']['spoil']) for s in (103303,103307)],diagnostics[c]['minimum_changed_questions']) for c in CAPS])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
