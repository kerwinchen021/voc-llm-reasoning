"""Audit when literal answer values first occur along billed Original70 calls."""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import re
import sys

import numpy as np
from tokenizers import Tokenizer
from audit_original_replacement import call_ledger
from measure_stream_review import ROOT, STUDY, batches
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL, hash_file
from voc_baseline.grading import grade_answer, numeric_value

# Values must be complete. An unfinished number at a checkpoint becomes visible later.
BASE = r"(?:\d{1,3}(?:,\d{3})+|\d+)"
NUMBER = re.compile(r"(?<![\w.])(?:[+−-]?\\(?:dfrac|tfrac|frac)\s*\{\s*[+−-]?\d+\s*\}\s*\{\s*[+−-]?\d+\s*\}|[+−-]?(?:"+BASE+r"(?:\.\d+)?|\.\d+)(?:\s*/\s*[+−-]?\d+|[eE][+−-]?\d+)?)(?!\w|\.\d)")
CONCLUSION = re.compile(r"(?:\\boxed\s*\{|(?:the |my |our )?(?:correct |final )?answer\s*(?:should be|would be|is|=|:)\s*(?:about |approximately |option )?[\s$\\{]*|(?:therefore|thus|hence|so)[, ]+(?:it(?:'s| is)|we get|there are|that(?:'s| is))?\s*)$", re.I)
EQUAL = re.compile(r"(?:=|equals|equal to|comes to|gives)\s*[\s$\\{]*$", re.I)
STEP = 32

@lru_cache(maxsize=32000)
def parsed(s):
    try:
        return numeric_value(s)
    except (ValueError, ZeroDivisionError):
        return None


def events(text, values, ended):
    out = []
    for m in NUMBER.finditer(text):
        if not ended and (m.end()==len(text) or text[m.end():] in (".",",","/","e","E","e-","e+")):
            continue
        value = parsed(m.group())
        if value not in values:
            continue
        left = text[max(0,m.start()-62):m.start()]
        # Location is the start of the literal, including numbers copied from the question.
        out.append((values.index(value), m.start(), bool(CONCLUSION.search(left)), bool(EQUAL.search(left))))
    return out


def features(text, es, prompt_events, n, stage, count):
    xs=[]
    for i in range(count):
        matches=[e for e in es if e[0]==i]
        support=[e for e in matches if e[2] or e[3]]
        tail=lambda offset:sum(e[1]>=len(text)-offset for e in matches)
        last=lambda group: np.exp(-max(0,len(text)-group[-1][1])/90) if group else 0.
        local=[np.log1p(len(matches)),last(matches),np.log1p(tail(80)),np.log1p(tail(240)),
               bool(es and es[-1][0]==i), np.log1p(sum(e[2] for e in matches)),
               np.log1p(sum(e[3] for e in matches)), last(support)]
        prompt=[np.log1p(sum(e[0]==i for e in prompt_events)), bool(prompt_events and prompt_events[-1][0]==i)]
        xs.append([*prompt,*local,*[x*min(n/256,2.) for x in local],*[x*(stage=="answer") for x in local]])
    return np.asarray(xs,dtype=float)


def collect(root,role):
    tok=Tokenizer.from_file(str(MODEL.with_name("tokenizer.json")))
    folder=root/ROOT/STUDY/role
    short=read(folder/"RECEIPTS.json")["batches"]
    matched={}
    if role=="transfer":
        live=read(folder.parent/"live/VERIFIED.json")["rows"]
        matched={(p,int(s),r["id"]):r for p,ss in live.items() for s,rs in ss.items() for r in rs}
    rows=[]
    hashes={}
    for name,(panel,qs,ctrl,_,digest) in batches(root,role):
        receipt=checked_batch(folder/name,short[name])
        assert receipt["source"]==digest
        hashes[name]=[digest,short[name]]
        for q,c in zip(qs,ctrl,strict=True):
            k=q["id"]; assert k==c["problem_id"]
            vals=options(q["question"]);values=list(map(numeric_value,vals))
            assert len(set(values))==len(vals)
            labels=[int(grade_answer(r"\boxed{"+v+"}",q["answer"],q["grader"]).correct) for v in vals]
            assert sum(labels)==1
            stem=q["question"].rsplit(" Answer choices are ",1)[0]
            prompt_events=events(stem,values,True)
            raw=c["raw"]; ledger=call_ledger(c)
            stages=[("initial", c["original_state"]["reasoning"])]
            assert "token_ids" not in (raw.get("verification") or {})
            for stage in ("continuation","answer"):
                if raw[stage] is not None: stages.append((stage,raw[stage]["token_ids"]))
            total_g=0;sub=0;states=[];first=None;first_cue=None;later_other=False;first_lane=None
            for (stage,ids),(submitted,g) in zip(stages,ledger,strict=True):
                assert len(ids)==g
                sub+=submitted
                for j in sorted(set(range(STEP,g+1,STEP))|({g} if g else set())):
                    txt=tok.decode(ids[:j],skip_special_tokens=True)
                    # At a length cap the text may end mid-number.
                    es=events(txt,values,False)
                    gold_events=[e for e in es if labels[e[0]]]
                    if first is None and gold_events:
                        first=total_g+j;first_lane=stage
                    if gold_events and any(e[1]>gold_events[0][1] and not labels[e[0]] for e in es):
                        later_other=True
                    if first is not None and first <= total_g and any(not labels[e[0]] for e in es):
                        later_other=True
                    if first_cue is None and any(e[2] or e[3] for e in gold_events):
                        first_cue=total_g+j
                    states.append(dict(n=total_g+j,sub=sub,stage=stage,local=j,
                                       x=features(txt,es,prompt_events,total_g+j,stage,len(vals))))
                total_g+=g
            assert total_g==c["output_tokens"] and sub==c["input_tokens_submitted"]
            original=int(grade_answer((raw.get("answer") or {}).get("text",""),q["answer"],q["grader"]).correct)
            control=matched.get((panel,int(c["seed"]),k))
            if control:
                assert (original,total_g,total_g+sub)==(control["original"],control["og"],control["ot"])
            else:
                assert original==int(c["correct"])
            early=receipt["rows"][k]["early"]["choice"]
            rows.append(dict(id=k,seed=int(c["seed"]),panel=panel,gold=labels.index(1),orig=original,
                        early=labels[early],gen=total_g,total=total_g+sub,first=first,first_cue=first_cue,
                        first_lane=first_lane,later_other=later_other,states=states,
                        emit=[len(tok.encode(r"\boxed{"+v+"}",add_special_tokens=False).ids) for v in vals]))
    return rows,hashes


def audit(root):
    rows,hashes=collect(root,"source")
    result=defaultdict(Counter)
    for r in rows:
        tag="original_only" if r["orig"] and not r["early"] else "all_other"
        c=result[str(r["seed"])+"_"+tag]
        c.update(n=1,seen64=int(r["first"] is not None and r["first"]<=64),
                 seen192=int(r["first"] is not None and r["first"]<=192),
                 half_budget=int(r["first"] is not None and 2*r["first"]<=r["gen"]),
                 seen=int(r["first"] is not None),later_competitor=int(r["later_other"]),
                 explicit_by192=int(r["first_cue"] is not None and r["first_cue"]<=192))
        c[r["first_lane"] or "absent"]+=1
    dest=root/ROOT/STUDY/"trajectory";dest.mkdir(exist_ok=True)
    atomic(dest/"SOURCE.json",dict(independent=False,role="training",source_hashes=hashes,runner=hash_file(Path(__file__)),
           checkpoint_tokens=STEP,by_seed=result, rows=[{k:v for k,v in r.items() if k not in ("states","emit")} for r in rows],
           scope="Original70 correct and measured 64-token two-order reader wrong. First completed numeric literal in generated text including option enumeration. Report first visible checkpoint, upper-bound time at 32-token resolution, and later different option mention; neither implies endorsement or reversal. Prompt not counted. Only literal numerals, including fractions."))
    print(dict(result))

if __name__=="__main__":audit(Path(sys.argv[1]).resolve())
