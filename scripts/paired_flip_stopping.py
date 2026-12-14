"""Fit paired correction/regression heads and select stopping rules on validation only."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from scripts.audit_compare_study import digest, require
from scripts.sequential_stopping import (LEVELS, causal_features, forecasts, policy_grid,
                                       policy_id, regress, should_stop)
from voc_baseline.grading import grade_answer
from voc_controller.pipeline import read_jsonl, write_json

STUDY = Path("artifacts/paired-flip-stopping-20261113")
BANK = Path("examples/cohorts/paired-flip-stopping-20261113")
PRIVATE = Path("outputs/paired-flip-cloud")
PREVIOUS = Path("artifacts/sequential-stopping-20261113")
PREVIOUS_BANK = Path("examples/cohorts/sequential-stopping-20261113")
VAL_N, TEST_N = 192, 512
THRESHOLDS = (-1.5, -.30, -.18, -.12, -.08, -.05, -.025, 0., .025, .05, .08, .12, .18, .30, 1.5)
PRICE = .04
TOKEN_TARGETS = (400, 450, 500, 550, 600, 650, 700, 750, 800, 900)
QUALITY_TARGETS = (.65, .70, .725, .75, .775, .80, .825, .85)
ANCHOR = "old/predicted_cost/384/0.04"
FIX384 = "fixed/384/0"
EXPOSURES = ("unchanged_wrong", "rescue", "spoil", "unchanged_correct")
NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
QUESTION_CLUES = (r"percent|%", r"\beach\b|\bper\b|every", r"ratio|fraction|twice|half|third",
                  r"remaining|left|more than|fewer|less than|difference", r"average|hours?|minutes?")
PREFIX_CLUES = (r"in total|altogether|therefore|so the|thus|finally|our answer|final answer",
                r"first|next|then|step", r"wait|misread|mistake|instead|but|again|double.check",
                r"\bneed to\b|\bshould\b|let me|how many", r"equals?|times|divided|multipl",
                r"\\boxed|\\frac|\\times", r"\?")

def read(path):
    return json.loads(Path(path).read_text())


def base_features(question, prompt_length, prefix):
    q, p = question.lower(), prefix.lower()
    recent = p[-520:]
    qn = set(NUMBER.findall(q))
    pn = set(NUMBER.findall(p))
    tail_nums = NUMBER.findall(recent)
    equations = re.findall(r"(\d+(?:\.\d+)?)\s*([+*/×÷−-])\s*(\d+(?:\.\d+)?)\s*=\s*(\d+(?:\.\d+)?)", p)
    mismatches = 0
    for left, sign, right, result in equations:
        a, b = float(left), float(right)
        if sign in ("/","÷") and b == 0:
            continue
        expected = a+b if sign=="+" else a-b if sign in ("−","-") else a*b if sign in ("*","×") else a/b
        mismatches += not np.isclose(expected, float(result), rtol=1e-3, atol=.015)
    extra = [len(q.split()), len(qn), len(pn-qn), len(qn-pn), len(equations), mismatches,
             len(tail_nums), len(set(tail_nums)), recent.count("="), len(re.findall(r"[+*/×÷]", recent)),
             *[len(re.findall(s,q)) for s in QUESTION_CLUES],
             *[len(re.findall(s,recent)) for s in PREFIX_CLUES]]
    return np.r_[causal_features(question,prompt_length,prefix),np.log1p(extra),
                 len(qn & pn)/max(1,len(qn))]


def design(base, level, cap):
    # Cell intercepts and early/late interactions, shared across question clusters.
    cell = [float((a,b)==(level,cap)) for a in LEVELS[:-1] for b in LEVELS if b>=a]
    gap=(cap-level)/640
    return np.r_[base, base*gap, base*(level==128), cell]


def fit_logistic(x, labels, weights):
    from sklearn.linear_model import LogisticRegression
    x, weights = np.asarray(x), np.asarray(weights)
    center = np.average(x,axis=0,weights=weights)
    scale = np.maximum(.25,np.sqrt(np.average((x-center)**2,axis=0,weights=weights)))
    model=LogisticRegression(C=.018,solver="lbfgs",max_iter=600,tol=1e-8)
    model.fit(np.clip((x-center)/scale,-4,4),labels,sample_weight=weights/weights.mean())
    return dict(center=center.tolist(),scale=scale.tolist(),coef=model.coef_.tolist(),
                intercept=model.intercept_.tolist(),classes=model.classes_.tolist())


def predict(head, designs):
    xx=np.clip((np.asarray(designs)-head["center"])/head["scale"],-4,4)
    logits=xx@np.asarray(head["coef"]).T+head["intercept"]
    if len(head["classes"])==2:
        p=1/(1+np.exp(-logits[:,0]))
        return np.column_stack([1-p,p])
    exp=np.exp(logits-logits.max(axis=1,keepdims=True))
    return exp/exp.sum(axis=1,keepdims=True)


def observations(trace, answer):
    return [(int(grade_answer(n["final_text"],answer,"numeric_v2").correct),
             len(n["reason_ids"])+len(n["final_ids"])) for n in trace["nodes"]]


def fit_heads(rows, gold):
    xx, yy, ww = [], [], []
    abs_x, abs_y, abs_w = [], [], []
    cells, counts, old = {}, np.zeros(4,int), {k:[] for k in LEVELS[:-1]}
    for row in rows:
        nodes=row["nodes"]
        outcomes=observations(row,gold[row["id"]])
        flips, absolute = [], []
        for i,node in enumerate(nodes[:-1]):
            level=LEVELS[i]
            base=base_features(row["question"],len(row["prompt"]),node["reason_text"])
            now, now_cost=outcomes[i]
            targets=[]
            for j,cap in enumerate(LEVELS[i:],i):
                later, cost=outcomes[min(j,len(nodes)-1)]
                targets.extend([later,(cost-len(node["reason_ids"]))/1024])
                vec=design(base,level,cap)
                absolute.append((vec,later))
                if cap>level:
                    category=2*now+later
                    flips.append((vec,category))
                    counts[category]+=1
                    cells.setdefault(f"{level}/{cap}",[]).append(cost-now_cost)
            old[level].append((base[:11],targets))
        for records,x,y,w in ((flips,xx,yy,ww),(absolute,abs_x,abs_y,abs_w)):
            for vec,kind in records:
                x.append(vec);y.append(kind);w.append(1/len(records))
    refit={}
    for level,items in old.items():
        x,y=zip(*items)
        refit[str(level)]=regress(np.asarray(x),np.asarray(y))
    return dict(paired=fit_logistic(xx,yy,ww),absolute=fit_logistic(abs_x,abs_y,abs_w),
                incremental_tokens={k:float(np.mean(v)) for k,v in cells.items()},
                refit={"heads":refit},training_ids=[r["id"] for r in rows],
                training_transitions=dict(zip(EXPOSURES,counts.tolist())),ridge_C=.018)


def prepare(reader_python,reader_path):
    from scripts.audit_dense_stop import official
    from scripts.audit_token004 import unpack
    from scripts.token004_design import COHORT, exclusions
    require(not (BANK/"manifest.json").exists(),"Bank already frozen")
    STUDY.mkdir(parents=True,exist_ok=True)
    BANK.mkdir(parents=True,exist_ok=True)
    official_file=Path("outputs/pinned-gsm8k/train.parquet")
    source_sha=read(PREVIOUS_BANK/"manifest.json")["official_train_sha256"]
    require(digest(official_file)==source_sha,"Different official GSM8K source")
    data=official(reader_python,reader_path,splits=("train",))["train"]
    parent=PREVIOUS/"sequential"
    archive=parent/"results.tar.gz"
    require(digest(archive)==read(parent/"AUDIT.json")["archive_sha256"],"Changed training archive")
    raw=PRIVATE/"training-archive"
    unpack(archive,raw)
    rows=[]
    for role in ("fit","evaluation"):
        old=read_jsonl(raw/"sequential"/(role+".jsonl"))
        require([r["id"] for r in old]==[r["id"] for r in read_jsonl(PREVIOUS_BANK/(role+".jsonl"))],"Wrong training roster")
        rows.extend(old)
    require(len({r["id"] for r in rows})==len(rows)==320,"Duplicate training subjects")
    gold={}
    for r in rows:
        d=data[int(r["id"].split(":")[-1])]
        require(d["question"]==r["question"],"Different official training question")
        gold[r["id"]]=d["answer"].rsplit("####",1)[1].strip()
    model=fit_heads(rows,gold)
    require(model["paired"]["classes"]==[0,1,2,3],"Missing training transition")
    write_json(STUDY/"heads.json",model)
    ids,texts=exclusions()
    for path in COHORT.glob("*.jsonl"):
        for r in read_jsonl(path):
            ids.add(r["id"]);texts.add(" ".join(r["question"].split()))
    require(set(gold)<=ids,"Training questions escaped exclusions")
    pool=[]
    for i,r in enumerate(data):
        pid=f"gsm8k:train:{i}"
        key=" ".join(r["question"].split())
        if pid in ids or key in texts:
            continue
        rank=hashlib.sha256(("paired-flip-stopping-v1|"+pid+"|"+key).encode()).digest()
        pool.append((rank,dict(id=pid,question=r["question"],answer=r["answer"].rsplit("####",1)[1].strip())))
        texts.add(key)
    pool=[r for _,r in sorted(pool)]
    require(len(pool)>=VAL_N+TEST_N,"Insufficient unused problems")
    for name,bank in (("validation",pool[:VAL_N]),("test",pool[VAL_N:VAL_N+TEST_N])):
        if name=="test":
            bank=[dict(id=r["id"],question=r["question"]) for r in bank]
        (BANK/(name+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in bank))
    prior=read(PREVIOUS/"CLEANUP.json")
    ceiling=read(PREVIOUS_BANK/"manifest.json")["cumulative_authorized_usd"]
    cap=4.50
    require(prior["running_instances"]==0 and prior["cumulative_planning_usd"]+cap<=ceiling,"Unreconciled budget")
    write_json(BANK/"manifest.json",dict(training_questions=len(rows),validation=VAL_N,test=TEST_N,
        prior_archive_sha256=digest(archive),heads_sha256=digest(STUDY/"heads.json"),
        old_heads_sha256=digest(PREVIOUS/"heads.json"),validation_sha256=digest(BANK/"validation.jsonl"),
        test_sha256=digest(BANK/"test.jsonl"),official_train_sha256=source_sha,levels=LEVELS,thresholds=THRESHOLDS,
        token_price=PRICE,token_targets=TOKEN_TARGETS,quality_targets=QUALITY_TARGETS,primary_token_budget=600,
        bootstrap_questions=2000,prior_planning_usd=prior["cumulative_planning_usd"],
        incremental_cap_usd=cap,cumulative_authorized_usd=ceiling,eligible_unused_questions=len(pool)))


def grid():
    names=[policy_id(p) for p in policy_grid() if p[0]=="fixed"]
    for origin in ("old","refit"):
        names.extend(origin+"/"+policy_id(p) for p in policy_grid() if p[0]!="fixed")
    for family in ("flip","absolute"):
        names.extend(f"{family}/{cap}/{t:g}" for cap in LEVELS for t in THRESHOLDS)
    return names


def scores(model, old, question, prompt_length, prefix, level):
    base=base_features(question,prompt_length,prefix)
    caps=[cap for cap in LEVELS if cap>=level]
    designs=[design(base,level,cap) for cap in caps]
    paired=predict(model["paired"],designs[1:])
    absolute=predict(model["absolute"],designs)[:,1]
    costs=np.asarray([model["incremental_tokens"][f"{level}/{cap}"] for cap in caps[1:]])
    flip=paired[:,1]-paired[:,2]-PRICE*costs/1024
    ab=absolute[1:]-absolute[0]-PRICE*costs/1024
    return dict(rescue=paired[:,1].tolist(),spoil=paired[:,2].tolist(),increment=costs.tolist(),
                flip=flip.tolist(),absolute=ab.tolist(),old=forecasts(old,level,base[:11]).tolist(),
                refit=forecasts(model["refit"],level,base[:11]).tolist())


def stop(name,level,finish,score):
    parts=name.split("/")
    family,cap,val=parts[-3],int(parts[-2]),float(parts[-1])
    if level>=cap or finish!="length":
        return True
    if family in ("flip","absolute"):
        return max(score[family][:(cap-level)//128])<=val+1e-12
    if family=="fixed":
        return False
    return should_stop((family,cap,val),level,finish,np.asarray(score[parts[0]]))


def decider(model,old):
    def choose(question,prompt_length,prefix,level,finish,live):
        score=scores(model,old,question,prompt_length,prefix,level) if level<LEVELS[-1] and finish=="length" else None
        return [p for p in live if stop(p,level,finish,score)],score
    return choose


def table(rows,gold,model,old,names,seals=None):
    values=np.zeros((len(rows),len(names),3),dtype=int)
    indices={name:i for i,name in enumerate(names)}
    choose=decider(model,old)
    for i,row in enumerate(rows):
        live=set(names)
        outcomes=observations(row,gold[row["id"]])
        for node,(correct,tokens) in zip(row["nodes"],outcomes,strict=True):
            level=node["level"]
            stops,score=choose(row["question"],len(row["prompt"]),node["reason_text"],level,node["reason_finish"],live)
            if seals is not None:
                saved=seals[row["id"],level]
                require(saved["live"]==len(live) and sorted(stops)==saved["stopped"],"Sealed decisions differ")
                if score is None:
                    require(saved["predictions"] is None,"Unexpected terminal forecast")
                else:
                    for field,arr in score.items():
                        np.testing.assert_allclose(arr,saved["predictions"][field],rtol=1e-8,atol=1e-10)
            for name in stops:
                values[i,indices[name]]=[correct,tokens,level]
            live.difference_update(stops)
        require(not live,"Unresolved policy")
    return values


def upper_hull(points):
    # Vertices of the attainable frontier. Ties retain the alphabetical configuration ID.
    chain=[]
    for cost,acc,name in sorted(points,key=lambda p:(p[0],-p[1],p[2])):
        if chain and (cost<=chain[-1][0]+1e-10 or acc<=chain[-1][1]+1e-12):
            continue
        while len(chain)>=2:
            x,y,_=chain[-2];u,v,_=chain[-1]
            if (v-y)*(cost-u)>(acc-v)*(u-x)+1e-10:
                break
            chain.pop()
        chain.append((float(cost),float(acc),name))
    return chain


def mixture(hull,mode,target):
    index=0 if mode=="tokens" else 1
    if (mode=="tokens" and target<hull[0][0]-1e-9) or (mode=="accuracy" and target>hull[-1][1]+1e-12):
        return None
    if target<=hull[0][index]+1e-12:
        return [[hull[0][2],1.]]
    for left,right in zip(hull,hull[1:]):
        if target<=right[index]+1e-12:
            weight=min(1.,max(0.,(target-left[index])/(right[index]-left[index])))
            return [[name,w] for name,w in ((left[2],1-weight),(right[2],weight)) if w>1e-12]
    return [[hull[-1][2],1.]]


def select(rows,gold,model,old,return_values=False):
    names=grid()
    values=table(rows,gold,model,old,names)
    means=values.mean(axis=0)
    by_name={name:(float(t),float(a),name) for name,(a,t,_) in zip(names,means)}
    families={"voc":[p for p in names if p.startswith("flip/")],
              "baseline":[p for p in names if not p.startswith("flip/")]}
    menus,vertices,recipes={}, {}, {}
    for family,ids in families.items():
        hull=upper_hull([by_name[p] for p in ids])
        vertices[family]=[p[2] for p in hull]
        menu=set(vertices[family])
        # Lock the preferred thresholds separately by cap and three deployment utilities.
        for cap in LEVELS:
            for price in (0.,.04,.12):
                subset=[p for p in ids if int(p.split("/")[-2])==cap]
                winner=min(subset,key=lambda p:(-(by_name[p][1]-price*by_name[p][0]/1024),by_name[p][0],p))
                menu.add(winner)
        recipes[family]={mode:{str(t):mixture(hull,mode,t) for t in targets}
                         for mode,targets in (("tokens",TOKEN_TARGETS),("accuracy",QUALITY_TARGETS))}
        menus[family]=sorted(menu)
    fixed_quality=by_name[FIX384][1]
    eligible=[p for p in families["voc"] if int(p.split("/")[-2])==384 and by_name[p][1]>=fixed_quality-1e-12]
    require(bool(eligible),"Missing fixed-384 endpoint in candidate grid")
    primary=min(eligible,key=lambda p:(by_name[p][0],-by_name[p][1],p))
    menus["voc"]=sorted(set(menus["voc"]+[primary]))
    lock=dict(menus=menus,validation_hull_vertices=vertices,recipes=recipes,primary_384=primary,
              primary_fixed384_validation_quality=fixed_quality,
              validation_metrics={p:dict(tokens=v[0],accuracy=v[1]) for p,v in by_name.items()},
              validation_ids=[r["id"] for r in rows])
    return (lock,values) if return_values else lock


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--reader-python")
    parser.add_argument("--reader-path")
    args=parser.parse_args()
    prepare(args.reader_python,args.reader_path)
