"""Learn a selective numeric reading action from disjoint author training passages."""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import re
import sys
from time import perf_counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from tokenizers import Tokenizer

from fit_first_state_evidence import mentions
from fit_passage_value_action import SPLIT,words,hit
from fit_retrieved_answer_adoption import collect
from mmlupro_blind_option_vectors import atomic
from mmlupro_exact_correction import stem
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
import portable_voc
from reserve_fresh_numeric_panels import CHOICES,SOURCE
from probe_prompt_option_margin import PANELS
from voc_baseline.grading import numeric_value

SMALL="zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS="twenty thirty forty fifty sixty seventy eighty ninety".split()
VALUES=dict(zip(SMALL,range(20)))|dict(zip(TENS,range(20,100,10)))
WORDS_PATTERN=r"\b(?:"+"|".join(VALUES)+r"|hundred|thousand)\b"
NUMBERS=re.compile(WORDS_PATTERN+r"(?:(?:[- ]+(?:and[- ]+)?)"+WORDS_PATTERN+r")*",re.I)


def quantity(match):
    tokens=re.findall(r"[a-z]+",match.group().lower());total=part=0;previous=""
    for t in tokens:
        if t=="and":continue
        if t=="hundred" and 0<part<10:part*=100
        elif t=="thousand" and part>0:total+=1000*part;part=0
        elif t in VALUES:
            if previous in VALUES and not (previous in TENS and 0<VALUES[t]<10):
                return match.group()
            part+=VALUES[t]
        else:return match.group()
        previous=t
    return str(total+part)


@lru_cache(maxsize=2048)
def features(question):
    txt=re.sub(r"\s+Express the answer in [^.]{1,50}\.\s*$","",stem(question)).strip()
    txt=re.sub(r"(?<=[.!?])(?=[A-Z])"," ",txt)
    parts=[p for x in SPLIT.split(txt) if (p:=x.strip())] or [txt]
    passage=parts[:-1];query=words(parts[-1]);targets=[numeric_value(v) for v in options(question)]
    ts=[words(p) for p in passage]
    freq=Counter(w for s in ts for w in s)
    weight={w:np.log1p(len(passage)/(freq[w]+1)) for w in query}
    sumw=sum(weight.values()) or 1.
    def overlap(s):return sum(weight[w] for w in s&query)/sumw
    matrix=np.zeros((len(targets),18))
    for i,p in enumerate(passage):
        literal={v for v,_,_ in mentions(p)}
        spoken={v for v,_,_ in mentions(NUMBERS.sub(quantity,p))}
        found=(literal|spoken).intersection(targets)
        window=set().union(*ts[max(0,i-1):i+2]);last=(i+1)/max(1,len(passage))
        for j,v in enumerate(targets):
            if v not in found:continue
            r=matrix[j];r[0]+=1;r[1]+=int(v in literal);r[2]+=int(v in spoken-literal)
            features=[overlap(ts[i]),overlap(window),1/len(found),last,1-last,
                      overlap(ts[i])/len(found),int(bool(re.search(r"%|per\s*cent",p,re.I))),
                      len(ts[i]&query),int(len(found)==1 and bool(query&ts[i]))]
            r[3:12]=np.maximum(r[3:12],features)
    available=int((matrix[:,0]>0).sum())
    for j,value in enumerate(targets):
        x=matrix[j]
        x[12:]=[available,len(passage),len(txt)/1000,len(query),value.denominator==1 if isinstance(value,Fraction) else float(value).is_integer(),float(value==0)]
    return matrix


def auxiliary(root):
    folder=root/"mmlu-next-action-training";reg=read(folder/"AUDIT.json")
    bankfile=root/"mmlu-author-nontest-development/cohort1151.jsonl"
    assert portable_voc.hash_file(bankfile)==reg["source_sha256"]
    old={};arc_alias=set()
    for path,h in reg["comparison_hashes"].items():
        p=root/path;assert portable_voc.hash_file(p)==h
        for line in p.read_text().splitlines():
            q=json.loads(line);old[q["id"]]=SOURCE.overlap.trigrams(q["question"].rsplit(CHOICES,1)[0])
    for p in read(root/"arc-author-train-numeric-development/AUDIT.json")["panels"].values():
        arc_alias.update(x[0] for x in p["mmlu_bank_matches"].values())
    ro={r["id"]:r for r in map(json.loads,bankfile.read_text().splitlines()) if r["source_split"]=="auxiliary_train" and r["id"] not in old and r["id"] not in arc_alias}
    grams={k:SOURCE.overlap.trigrams(q["question"].rsplit(CHOICES,1)[0]) for k,q in ro.items()}
    near=SOURCE.overlap.nearest(old,grams);ids=[k for k in ro if grams[k] and near[k][1]<SOURCE.overlap.CUTOFF]
    assert len(ids)==reg["eligible"]
    checked=sorted(ids,key=lambda k:sha256(k.encode()).digest());unique=[]
    for k in checked:
        if all(len(grams[k]&grams[j])<SOURCE.overlap.CUTOFF*len(grams[k]|grams[j]) for j in unique):
            unique.append(k)
    chosen=[json.loads(x)["id"] for x in (folder/"cohort.jsonl").read_text().splitlines()]
    assert len(chosen)==128 and set(chosen)<=set(ids)
    return ro,{"128":chosen,"all":unique},dict(pool=portable_voc.hash_file(bankfile),selection=portable_voc.hash_file(folder/"AUDIT.json"),
        eligible=len(ids),deduplicated=len(unique),max_similarity_to_protected=max(near[k][1] for k in unique))


def fit(bank,ids):
    xs=np.concatenate([features(bank[k]["question"]) for k in ids])
    ys=np.concatenate([hit(bank[k]) for k in ids])
    return HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=7,min_samples_leaf=24,
        l2_regularization=5,random_state=7327,early_stopping=False).fit(xs,ys)


def infer(model,q):
    x=features(q)
    if not x[:,0].any():return None
    scores=model.predict_proba(x)[:,1];legal=np.flatnonzero(x[:,0])
    ordered=legal[np.argsort(-scores[legal],kind="stable")];top=int(ordered[0]);p=scores[top]
    if len(ordered)>1 and p-scores[ordered[1]]<1e-8:return None
    return top,float(p),int(len(legal)),float(p-scores[ordered[1]]) if len(ordered)>1 else float(p)


def run(root):
    bank,sets,orig=auxiliary(root);groups,totals=collect(root);folder=root/"short-option-rotation-development/mmlu-transfer"
    qs={r["id"]:r["question"] for name in PANELS for r in map(json.loads,(root/name/"cohort.jsonl").read_text().splitlines())}
    arc=root/"arc-author-train-numeric-development";file=read(arc/"AUDIT.json")["panels"]["ARC-Challenge"]["file"]
    qs.update({r["id"]:r["question"] for r in map(json.loads,(arc/file).read_text().splitlines())})
    tokenizer=Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    controls=read(folder/"ENTRY_PATH_PORTFOLIO.json")["ledger"]
    shorts=read(folder/"short-costs/AUDIT.json")["rows"]
    byid={}
    for unit,v in controls.items():
        seed=int(unit.split("/")[-1])
        for k in v["ids"]:byid[k,seed]=v
    candidates={};checks={};scores={}
    rs=[r for rows in groups.values() for r in rows]
    def evaluate(rows,picks,threshold):
        summary={};chosen={};skips={}
        for r in rows:
            g,s,k=r["group"],r["seed"],r["id"];key=f"{g}/{s}"
            row=summary.setdefault(key,Counter());p=picks[k]
            ok=p is not None and p[1]>=threshold;idx=p[0] if ok else r["base_choice"]
            h=int(r["y"][idx]) if ok else r["basehit"];delta=idx!=r["base_choice"]
            emit=len(tokenizer.encode(options(qs[k])[idx]+"}",add_special_tokens=False).ids) if ok else 0
            row.update(n=1,correct=h,base=r["basehit"],original=r["original"],accepted=int(ok),
                changed=int(ok and delta),fix=int(h>r["basehit"]),spoil=int(h<r["basehit"]),emitted=emit)
            if ok:
                chosen[f"{k}/{s}"]=idx
                sq=shorts.get(f"{k}/{s}")
                if sq:row.update(avoided_gen=sq["fallback"][1],avoided_total=sq["fallback"][2])
                elif (k,s) in byid:
                    v=byid[k,s];skips.setdefault((key,tuple(v["ids"])),[set(),v])[0].add(k)
        for (key,ids),(gone,v) in skips.items():
            if set(ids)==gone:summary[key].update(avoided_gen=v["generated"],avoided_total=v["generated"]+v["submitted"])
        for key,row in summary.items():
            g,s=key.split("/");ref=totals[g,int(s)]
            row.update(original_gen=ref["original_gen"],original_total=ref["original_total"],base_gen=ref["base_gen"],
                       base_total=ref["base_total"],complete_gen=ref["base_gen"]+row["emitted"],complete_total=ref["base_total"]+row["emitted"])
            row["early_gen_upper"]=row["complete_gen"]-row["avoided_gen"];row["early_total_upper"]=row["complete_total"]-row["avoided_total"]
        return dict(by_seed=summary,accepted=chosen)
    train=[r for r in rs if r["group"].startswith("fit_")];test=[r for r in rs if not r["group"].startswith("fit_")]
    for tag,ids in sets.items():
        reg=fit(bank,ids);start=perf_counter()
        picks={k:infer(reg,q) for k,q in qs.items()};elapsed=perf_counter()-start
        checks[tag]=dict(n=len(ids),inference_seconds=elapsed,questions=len(qs),ids_sha=sha256("\n".join(ids).encode()).hexdigest())
        for threshold in (.35,.45,.55,.65,.75,.85,.95,1.):
            scores[tag,threshold]=evaluate(train,picks,threshold)["by_seed"]
        candidates[tag]=picks
    def rank(k):
        ss=scores[k].values()
        return (-max(max(0,2*s["early_gen_upper"]/s["original_gen"]-1) for s in ss),
                min(s["correct"]-s["original"] for s in ss),sum(s["correct"] for s in ss),-sum(s["early_gen_upper"] for s in ss))
    selected=max(scores,key=rank);tag,threshold=selected
    result=evaluate(test,candidates[tag],threshold)
    per_pool={}
    for tag in sets:
        k=max((k for k in scores if k[0]==tag),key=rank);per_pool[tag]=dict(threshold=k[1],result=evaluate(test,candidates[tag],k[1])["by_seed"])
    atomic(folder/"QUANTITY_ACTION.json",dict(runner=portable_voc.hash_file(Path(__file__)),independent=False,sources=orig,checks=checks,
        chosen=list(selected),result=result,per_pool=per_pool,training={str(k):v for k,v in scores.items()},
        scope="Quantity extractor learns from disjoint MMLU auxiliary training questions. Uses written and numeral forms in the passage; word overlap with the query and surrounding sentences. The 96 prior fit questions select pool size and minimum posterior. Both complementary rosters and ARC-Challenge remain development. Complete costs charge every logged fallback and every emitted replacement including unchanged accepted choices. Early upper bounds subtract only whole attributable skipped bills; real subset grouping and wall time need physical checking."))
    print(selected,orig)
    for k,s in result["by_seed"].items():print(k,*[s[t] for t in ("correct","base","original","accepted","fix","spoil","early_gen_upper","complete_gen","complete_total")])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
