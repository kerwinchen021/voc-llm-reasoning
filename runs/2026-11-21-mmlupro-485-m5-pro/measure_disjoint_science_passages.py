"""Check a held-source science passage against bare and length-matched unrelated reads."""
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from tokenizers import Tokenizer
import portable_voc
from buy_native_answer import ROOT
from collect_menu_training_returns import REL
from collect_sciq_word_reviews import bind,register
from measure_capped_original_tail import source
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import REG,options
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from run_native_entry_dispute_smoke import entry_two
from run_resume16_transfer import panels
from stage_range_training import lines
from stage_sciq_numeric_training import FILE,SHA,stem
from reserve_fresh_numeric_panels import SOURCE
from voc_baseline.grading import grade_answer


def prepare(root):
    study=root/ROOT/REL/"common-menu";ids=read(study/"TRAINING.json")["rows"]
    questions,refs=source(root)
    original={k:questions[k] for k,v in ids.items() if v["group"]=="paired47"}
    bank={k:("source47",v) for k,v in original.items()}
    word,_,_,_=bind(root)
    for panel,qs,_,_,_ in panels(root,word).values():
        bank.update({q["id"]:(panel,q) for q in qs})
    assert len(bank)==103
    protected=[stem(q["question"]) for _,q in bank.values()]
    hidden=sorted((root/"mmlu-blind-fusion-holdout-protocol").glob("*.prompts.jsonl"))
    assert len(hidden)==3
    for f in hidden:protected.extend(stem(q["question"]) for q in lines(f))
    assert len(protected)==208
    zip_path=Path.home()/"Library/Application Support/VoC Runtime/source-cache/SciQ.zip"
    assert hash_file(zip_path)==SHA
    with ZipFile(zip_path) as z:records=json.loads(z.read(FILE))
    cut=.75;gram=SOURCE.overlap.trigrams
    blocked_ids={int(k.rsplit(":",1)[1]) for k in bank if k.startswith("sciq:train:")}
    blocked_q={"held/"+str(i):gram(q) for i,q in enumerate(protected)}
    blocked_passage={"text/"+str(i):gram(records[i]["support"]) for i in blocked_ids if records[i]["support"].strip()}
    source_grams={i:gram(r["question"]) for i,r in enumerate(records) if r["support"].strip()}
    near_q=SOURCE.overlap.nearest(blocked_q,source_grams)
    supports={i:gram(records[i]["support"]) for i in source_grams}
    near_s=SOURCE.overlap.nearest({**blocked_q,**blocked_passage},supports)
    # Remove copied or contained source passages as well as near duplicates by Jaccard.
    verbatim=[records[i]["support"].strip().casefold() for i in blocked_ids if len(records[i]["support"].strip())>=24]
    ids=[];seen=set()
    for i in supports:
        text=records[i]["support"].strip().casefold()
        if i in blocked_ids or text in seen or near_q[i][1]>=cut or near_s[i][1]>=cut:continue
        if any(t in text or text in t for t in verbatim):continue
        seen.add(text);ids.append(i)
    docs=[records[i]["question"]+" "+records[i]["support"] for i in ids]
    vec=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,stop_words="english")
    x=vec.fit_transform(docs);tok=Tokenizer.from_file(str(MODEL.with_name("tokenizer.json")))
    tokens={i:tok.encode(records[i]["support"],add_special_tokens=False).ids[:128] for i in ids}
    decisions={}
    for k,(_,q) in sorted(bank.items()):
        similarities=(vec.transform([stem(q["question"])])@x.T).toarray()[0]
        ix=int(np.argmax(similarities));best=ids[ix];width=len(tokens[best])
        rng=np.random.default_rng(int.from_bytes(sha256(k.encode()).digest()[:8],"little"))
        random=next(ids[j] for j in rng.permutation(len(ids)) if j!=ix and len(tokens[ids[j]])>=width and similarities[j]<.04)
        decisions[k]=dict(best=best,random=random,length=width,cosine=float(similarities[ix]),
            retrieved=tok.decode(tokens[best],skip_special_tokens=True),unrelated=tok.decode(tokens[random][:width],skip_special_tokens=True))
    return study,bank,decisions,ids


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    study,bank,decisions,ids=prepare(root);out=study/"passage";out.mkdir(exist_ok=True)
    _,qmodel,plan,_=bind(root)
    seal=register(out/"REGISTRATION.json",dict(runner=hash_file(Path(__file__)),source_zip=SHA,member=FILE,seed_scope="deterministic greedy letter logits",
        selected={k:{f:x for f,x in d.items() if f not in ("retrieved","unrelated")} for k,d in decisions.items()},
        corpus=sha256(json.dumps(ids).encode()).hexdigest(),n_sources=len(ids),qmodel=qmodel.sha256,
        scope="47 source and 56 exposed science development questions. TF-IDF over permitted SciQ training questions and supports; exclude queried SciQ rows, exact and near-overlapping question/supports and formal prompt-only stems before retrieval. Never use science answer fields for ranking. Bare, top passage and unrelated length-matched passage with identical two cyclic letter reads. No stochastic seeds or independent outcome."))
    b=None;receipts={};stats={};results={}
    items=list(sorted(bank))
    for offset in range(0,len(items),8):
        keys=items[offset:offset+8];p=out/f"{offset//8:03d}.json"
        if not p.exists():
            if b is None:b,_,_=v60.gate.backend_for(REG,plan)
            raw={};tick=perf_counter()
            for k in keys:
                _,q=bank[k];row={};d=decisions[k]
                for condition in ("bare","retrieved","unrelated"):
                    text=q["question"] if condition=="bare" else "Reference passage: "+d[condition]+"\n\nQuestion: "+q["question"]
                    draws=entry_two(b,text);vals=options(q["question"])
                    scores=np.mean([np.asarray(v["logits"])[np.argsort(v["order"])] for v in draws],axis=0)
                    choice=int(np.argmax(scores));answer=r"\boxed{"+vals[choice]+"}"
                    g=sum(v["generated"] for v in draws)+len(b.encode(answer))
                    row[condition]=dict(choice=choice,draws=draws,text=answer,gen=g,total=g+sum(v["submitted"] for v in draws))
                raw[k]=row
            atomic(p,dict(registration=seal,rows=raw,seconds=perf_counter()-tick))
        saved=read(p);assert saved["registration"]==seal;receipts[p.name]=hash_file(p)
        for k,row in saved["rows"].items():
            panel,q=bank[k];results[k]={}
            for arm,v in row.items():
                hit=int(grade_answer(v["text"],q["answer"],q["grader"]).correct)
                triple=[hit,v["gen"],v["total"]];results[k][arm]=triple
                stats.setdefault(panel,{}).setdefault(arm,np.zeros(3,int))[:]+=triple
        print(p.name,flush=True)
    stats={panel:{arm:vec.tolist() for arm,vec in group.items()} for panel,group in stats.items()}
    atomic(out/"AUDIT.json",dict(registration=seal,receipts=receipts,by_panel=stats,rows=results))
    print(stats)

if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(root)
