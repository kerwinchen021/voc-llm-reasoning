"""Fit absolute prompt-level prices to the source trajectories and check routed bill forecasts."""
from pathlib import Path
import sys
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from collect_sciq_word_reviews import register
from fit_range_actions import sources
from fit_science_entry_q import features,learn
from fit_sciq_short_purchase import folds
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_resume16_transfer import panels
from stage_range_training import ROOT

def vector(text):
    words,cols=features(text)
    vals=options(text)
    return np.r_[cols,len(text),len(text.split()),len(words.splitlines()),sum(c.isdigit() for c in text),
                 max(map(len,vals)),sum(map(len,vals))]


def train(rows):
    x=np.stack([vector(r["question"]) for r in rows]);scale=StandardScaler().fit(x)
    # Average seeds at the question level to avoid fitting seed-specific artifacts.
    y=np.array([r["outcomes"] for r in rows])[:,:,:,1:].mean(axis=1).reshape(len(rows),8)
    mdl=Ridge(alpha=20.).fit(scale.transform(x),y)
    return dict(mean=scale.mean_.tolist(),scale=scale.scale_.tolist(),coef=mdl.coef_.tolist(),bias=mdl.intercept_.tolist())


def predict(fit,texts):
    x=(np.stack([vector(t) for t in texts])-fit["mean"])/fit["scale"]
    vals=np.maximum(1.,(x@np.array(fit["coef"]).T+fit["bias"]).reshape(-1,4,2))
    vals[:,:,1]=np.maximum(vals[:,:,1],vals[:,:,0])
    return vals


def wape(actual,pred):
    return (100*abs(actual-pred).sum(axis=0)/actual.sum(axis=0)).tolist()


def run(root):
    stage=root/ROOT/"range-training-mixed";word=root/ROOT/"sciq/word-numbers"
    rows=sources(root);costs=np.array([r["outcomes"] for r in rows])[:,:,:,1:]
    split=folds(rows,5);new=np.zeros((len(rows),2,2));old=np.zeros_like(new);actual=np.zeros_like(new)
    for j in range(5):
        idx=[i for i,r in enumerate(rows) if split[r["id"]]==j]
        tr=[r for r in rows if split[r["id"]]!=j];te=[rows[i] for i in idx]
        a,q=learn(tr,te)
        pred=predict(train(tr),[r["question"] for r in te])
        early=np.array([r["outcomes"] for r in tr])[:,:,0,1:].mean(axis=0)
        for k,i in enumerate(idx):
            new[i]=pred[k,a[k]]
            old[i]=early+1024*q[k,a[k],1:]
            actual[i]=costs[i,:,a[k]]
    full=train(rows)
    cv={s:dict(original=wape(actual[:,j],old[:,j]),new=wape(actual[:,j],new[:,j])) for j,s in enumerate(("103303","103307"))}
    h=register(stage/"ABSOLUTE_COST_FROZEN.json",dict(fit=full,source=hash_file(stage/"actions/MATRIX.json"),
               prior=hash_file(stage/"FROZEN.json"),runner=hash_file(Path(__file__)),source_cv=cv,
               scope="Four absolute prices fitted jointly by ridge alpha 20 to average per-question arms; only visible text length, options and numeric features. Changes forecasts only. No retuning by target or arm, no latency forecasting."))
    if not (stage/"live/VERIFIED.json").is_file():
        print("frozen",cv);return
    live=read(stage/"live/VERIFIED.json");qs={}
    for _,items,_,_,_ in panels(root,word).values():
        qs.update({v["id"]:v["question"] for v in items})
    result={}
    for panel,ss in live["details"].items():
        result[panel]={}
        for seed,rr in ss.items():
            actual=np.array([[r["gen"],r["total"]] for r in rr])
            prior=[[r["forecast_gen"],r["forecast_total"]] for r in rr]
            pred=predict(full,[qs[r["id"]] for r in rr])[np.arange(len(rr)),[r["action"] for r in rr]]
            result[panel][seed]=dict(previous_wape=wape(actual,prior),absolute_wape=wape(actual,pred),
                actual=actual.sum(axis=0).tolist(),forecast=pred.sum(axis=0).tolist())
    atomic(stage/"ABSOLUTE_COST_TRANSFER.json",dict(registration=h,real_bills=hash_file(stage/"live/VERIFIED.json"),
        by_panel=result,scope="Development only. Forecasts compared at identical deployed actions and bills. WAPE columns generated, total."))
    print(result)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
