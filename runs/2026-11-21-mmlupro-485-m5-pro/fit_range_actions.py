"""Compare source additions at fixed Q settings, then freeze the full source fit for live execution."""
from pathlib import Path
import json
import sys
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from collect_sciq_word_reviews import register,roster
from fit_science_entry_q import SEEDS,features,learn,summary
from fit_sciq_short_purchase import folds
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_resume16_transfer import panels
from stage_range_training import ROOT,lines
from voc_baseline.grading import grade_answer


def freeze_fit(train):
    items=[features(q["question"]) for q in train]
    words=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)
    tx=words.fit_transform([z[0] for z in items]).toarray()
    scale=StandardScaler().fit([z[1] for z in items])
    x=np.column_stack([scale.transform([z[1] for z in items]),tx])
    vals=np.array([r["outcomes"] for r in train],dtype=float)
    y=(vals-vals[:,:,:1,:]).mean(axis=1);y[:,:,1:]/=1024
    coefs=[];intercepts=[]
    for j in range(5):
        idx=np.random.default_rng(7001+j).choice(len(train),len(train),replace=True)
        fit=Ridge(alpha=20.).fit(x,y.reshape(len(train),-1),sample_weight=np.bincount(idx,minlength=len(train)))
        coefs.append(fit.coef_.tolist());intercepts.append(fit.intercept_.tolist())
    return dict(vocabulary=words.vocabulary_,idf=words.idf_.tolist(),mean=scale.mean_.tolist(),scale=scale.scale_.tolist(),
        heads=coefs,intercepts=intercepts,early_means=vals[:,:,0,:].mean(axis=0).tolist())


def predictor(frozen):
    words=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,vocabulary=frozen["vocabulary"])
    words.idf_=np.array(frozen["idf"])
    coef=np.mean(frozen["heads"],axis=0);bias=np.mean(frozen["intercepts"],axis=0)
    def apply(questions):
        xs=[features(q) for q in questions]
        z=(np.array([r[1] for r in xs])-frozen["mean"])/frozen["scale"]
        x=np.column_stack([z,words.transform([r[0] for r in xs]).toarray()])
        out=(x@coef.T+bias).reshape(len(questions),4,3)
        return np.argmax(out[:,:,0]-.1*out[:,:,1],axis=1),out
    return apply


def sources(root):
    src=root/ROOT/"sciq";word=src/"word-numbers";out=root/ROOT/"range-training-mixed"
    old=read(word/"action-matrix/MATRIX.json");new=read(out/"actions/MATRIX.json")
    rows=[]
    for form,bank,mat in [("digit",lines(src/"train.jsonl"),old),("word",roster(word,"training"),old),
                          ("additional",lines(out/"training.jsonl"),new)]:
        for q in bank:
            name=q.get("training_group",form)
            rows.append(dict(id=q["id"],question=q["question"],form=name,outcomes=[mat["matrix"][q["id"]][s] for s in SEEDS]))
    assert len(set(r["id"] for r in rows))==len(rows)==170
    return rows


def arc_menu(root):
    f=root/"short-option-rotation-development";word=root/ROOT/"sciq/word-numbers"
    early=read(f/"live-complete/AUDIT.json");ep={Path(n).name:(f/n,h) for n,h in early["receipts"].items()}
    s16=word/"resume16-live";s64=word/"arc-resume-menu";cheap=f/"mmlu-transfer/arc-all-short"
    a16=read(s16/"AUDIT.json");a64=read(s64/"AUDIT.json");ca=read(cheap/"AUDIT.json")
    by_id={}
    for n,(panel,qs,original,_,_) in panels(root,word).items():
        if panel!="ARC-Challenge":continue
        e=checked_batch(*ep[n])["rows"];r16=checked_batch(s16/n,a16["receipts"][n])["rows"]
        r64=checked_batch(s64/n,a64["receipts"][n])["rows"];sh=checked_batch(cheap/n,ca["receipts"][n])["rows"]
        seed=Path(n).stem.split("-")[-1]
        for q,b,l,h,orig in zip(qs,e,r16,r64,original,strict=True):
            k=q["id"];assert k==b["id"]==l["id"]==h["id"]==orig["problem_id"]
            z=sh[k];hit=lambda t:int(grade_answer(t,q["answer"],q["grader"]).correct)
            actions=[[hit(r"\boxed{"+b["value"]+"}"),b["gen"],b["total"]],[hit(l["text"]),l["gen"],l["total"]],
                     [hit(h["text"]),h["gen"],h["total"]],[hit(z["answer"]),z["gen"],z["gen"]+z["sub"]]]
            item=by_id.setdefault(k,dict(id=k,question=q["question"],records={},baseline={}))
            item["records"][seed]=actions
            item["baseline"][seed]=[hit((orig["raw"].get("answer") or {}).get("text","")),orig["output_tokens"],orig["output_tokens"]+orig["input_tokens_submitted"]]
    for item in by_id.values():item["outcomes"]=[item["records"][s] for s in SEEDS]
    return list(by_id.values())


def run(root):
    out=root/ROOT/"range-training-mixed";rows=sources(root)
    prior={"digit","word"};variants={"old":prior,"plus_science":prior|{"metric","customary"},"plus_tables":prior|{"table"},
                                    "both":prior|{"table","metric","customary"}}
    frozen=freeze_fit(rows);func=predictor(frozen)
    choices,raw=func([r["question"] for r in rows]);ref,val=learn(rows,rows)
    assert np.array_equal(choices,ref) and np.allclose(raw,val,atol=1e-10)
    ck=register(out/"FROZEN.json",json.loads(json.dumps(dict(frozen,runner=hash_file(Path(__file__)),
        training_hash=hash_file(out/"actions/MATRIX.json"),old_matrix=hash_file(root/ROOT/"sciq/word-numbers/action-matrix/MATRIX.json"),
        scope="Primary all 170, no hyperparameter search. Seed-averaged paired action returns. Five question bootstraps; 0.1 per 1024 generated tokens. Frozen before scoring transfer."))))
    arc=arc_menu(root);ablations={}
    for name,forms in variants.items():
        tr=[r for r in rows if r["form"] in forms];cv=folds(tr,5);selection=np.zeros(len(tr),int)
        for j in range(5):
            ix=[i for i,r in enumerate(tr) if cv[r["id"]]==j]
            selection[ix],_=learn([r for r in tr if cv[r["id"]]!=j],[tr[i] for i in ix])
        actions,_=learn(tr,arc)
        ablations[name]=dict(n=len(tr),source_cv=summary(tr,selection),arc_replay=summary(arc,actions),
            arc_selected={r["id"]:int(a) for r,a in zip(arc,actions,strict=True)})
    full_choice,_=func([r["question"] for r in arc])
    assert full_choice.tolist()==list(ablations["both"]["arc_selected"].values())
    gold=np.sum([[r["baseline"][s] for s in SEEDS] for r in arc],axis=0)
    atomic(out/"ABLATIONS.json",dict(independent=False,frozen=ck,baseline=gold.tolist(),configs=ablations,
        scope="Costs and correctness on ARC are replays from four measured component arms under their original batch composition; source ablations use identical features, fit and seed schedule. ARC prompt shapes informed selection of training examples."))
    for n,a in ablations.items():print(n,a["arc_replay"]["choices"],a["arc_replay"]["actual"],"cv",a["source_cv"]["actual"])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
