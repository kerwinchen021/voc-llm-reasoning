"""Question-level repeated-label learning and validation-only policy selection."""
from __future__ import annotations

import time
import numpy as np

from scripts.audit_compare_study import require
from scripts.paired_flip_stopping import base_features, upper_hull, mixture
from scripts.repeated_pilot_design import CAPS
from voc_baseline.grading import grade_answer


def arrays(rows, gold):
    correct = np.empty((len(rows), len(rows[0]["rollouts"]), len(CAPS)))
    tokens = np.empty_like(correct)
    for i, row in enumerate(rows):
        for j, repeat in enumerate(row["rollouts"]):
            require([a["cap"] for a in repeat] == list(CAPS), "Incomplete action menu")
            for k, action in enumerate(repeat):
                correct[i,j,k] = grade_answer(action["final_text"], gold[row["id"]], "numeric_v2").correct
                tokens[i,j,k] = len(row["prefix_ids"])+len(action["reason_ids"])+len(action["final_ids"])
    return correct, tokens


def targets(correct, tokens):
    n = len(correct)
    joint = []
    stop = correct[:,:,0].astype(int)
    for k in range(1, len(CAPS)):
        label = 2*stop+correct[:,:,k].astype(int)
        joint.append(np.stack([(label == c).mean(axis=1) for c in range(4)], axis=1))
    # First output is absolute STOP correctness. The rest are paired joint classes.
    return np.column_stack([stop.mean(axis=1), *joint, tokens.mean(axis=1)/1024])


def numeric(rows):
    return np.asarray([base_features(r["question"], len(r["prompt_ids"]), r["prefix_text"]) for r in rows])


def transform(head, x, hidden):
    if head["mode"] == "semantic":
        projected = (hidden-np.asarray(head["hidden_mean"])) @ np.asarray(head["hidden_components"]).T
        x = np.column_stack([x, projected])
    return np.clip((x-np.asarray(head["center"]))/np.asarray(head["scale"]), -6, 6)


def fit_head(x, hidden, y, mode, alpha):
    from sklearn.decomposition import PCA
    head = dict(mode=mode, alpha=float(alpha))
    design = x
    if mode == "semantic":
        pca = PCA(n_components=min(16,len(hidden)-1,hidden.shape[1]), svd_solver="full")
        projected = pca.fit_transform(hidden)
        head.update(hidden_mean=pca.mean_.tolist(), hidden_components=pca.components_.tolist())
        design = np.column_stack([x, projected])
    head.update(center=design.mean(axis=0).tolist(), scale=np.maximum(design.std(axis=0), .05).tolist())
    z = transform(head, x, hidden)
    mean_x, mean_y = z.mean(axis=0), y.mean(axis=0)
    z = z-mean_x
    coef = np.linalg.solve(z.T@z+alpha*np.eye(z.shape[1]), z.T@(y-mean_y))
    head.update(coef=coef.tolist(), intercept=(mean_y-mean_x@coef).tolist())
    return head


def predict(head, x, hidden):
    raw = transform(head,x,hidden) @ np.asarray(head["coef"])+head["intercept"]
    pstop = np.clip(raw[:,0],0,1)
    joint = np.maximum(raw[:,1:9].reshape(-1,2,4),0)
    sums = joint.sum(axis=2,keepdims=True)
    joint = np.divide(joint, sums, out=np.full_like(joint,.25), where=sums>1e-12)
    gain = np.column_stack([np.zeros(len(raw)), joint[:,:,1]-joint[:,:,2]])
    cost = np.maximum(raw[:,9:12]*1024,1)
    return dict(stop=pstop, gain=gain, tokens=cost, rescue=joint[:,:,1], spoil=joint[:,:,2])


def fit_models(rows, hidden, gold):
    from sklearn.model_selection import KFold
    x = numeric(rows)
    correct, tokens = arrays(rows,gold)
    y = targets(correct,tokens)
    truth = correct.mean(axis=1)[:,1:]-correct.mean(axis=1)[:,0,None]
    candidates = []
    for mode in ("numeric","semantic"):
        for alpha in (1.,10.,100.):
            oof = np.zeros_like(truth)
            for train, hold in KFold(6,shuffle=True,random_state=20261114).split(rows):
                head = fit_head(x[train],hidden[train],y[train],mode,alpha)
                oof[hold] = predict(head,x[hold],hidden[hold])["gain"][:,1:]
            candidates.append(dict(mode=mode,alpha=alpha,net_gain_mse=float(np.mean((oof-truth)**2))))
    chosen = min(candidates,key=lambda r:(r["net_gain_mse"],r["mode"],r["alpha"]))
    models = {}
    for mode in ("numeric","semantic"):
        choice = min([c for c in candidates if c["mode"]==mode],key=lambda c:(c["net_gain_mse"],c["alpha"]))
        models[mode] = fit_head(x,hidden,y,mode,choice["alpha"])
    models["single_repeat"] = fit_head(x,hidden,targets(correct[:,:1],tokens[:,:1]),chosen["mode"],chosen["alpha"])
    return dict(models=models,primary_model=chosen["mode"],candidate_cv=candidates,
                training_ids=[r["id"] for r in rows], training_repeats=correct.shape[1],
                mean_tokens=tokens.mean(axis=(0,1)).tolist(), token_p95=np.quantile(tokens,.95,axis=(0,1)).tolist(),
                single_repeat_note="Same selected feature family and regularization; repeat-0 labels only, descriptive ablation")


def policy_grid():
    cells = [dict(name=f"fixed/{cap}",family="fixed",index=i) for i,cap in enumerate(CAPS)]
    for model in ("numeric","semantic","single_repeat"):
        for family in ("voc","mean_cost"):
            for price in (0.,.01,.025,.04,.08,.15,.3,.6):
                cells.append(dict(name=f"{family}/{model}/{price:g}",family=family,model=model,value=price))
        for threshold in (-.15,-.08,-.04,0.,.04,.08,.15):
            cells.append(dict(name=f"gain/{model}/{threshold:g}",family="gain",model=model,value=threshold))
        for cap in (256,384):
            for threshold in (.5,.6,.7,.8,.9,.95):
                cells.append(dict(name=f"confidence/{model}/{cap}/{threshold:g}",family="confidence",model=model,
                                  value=threshold,index=CAPS.index(cap)))
    return cells


def choose(cell, predictions, model, rows):
    n = len(rows)
    if cell["family"] == "fixed":
        choices = np.full(n,cell["index"],dtype=int)
    else:
        pred = predictions[cell["model"]]
        gain = pred["gain"].copy()
        if cell["family"] in ("voc","mean_cost"):
            cost = pred["tokens"] if cell["family"]=="voc" else np.tile(model["mean_tokens"],(n,1))
            choices = np.argmax(gain-cell["value"]*(cost-cost[:,0,None])/1024,axis=1)
        elif cell["family"] == "gain":
            gain[:,1:] -= cell["value"]
            choices = np.argmax(gain,axis=1)
        else:
            choices = np.where(pred["stop"]>=cell["value"],0,cell["index"])
    # Naturally finished prefixes require finalization, not additional reasoning.
    choices[np.array([r["prefix_finish"]!="length" for r in rows])] = 0
    return choices


def decisions(model, rows, hidden):
    start = time.perf_counter()
    x = numeric(rows)
    pred = {k:predict(v,x,hidden) for k,v in model["models"].items()}
    cells = policy_grid()
    choices = {c["name"]:choose(c,pred,model,rows).tolist() for c in cells}
    return dict(ids=[r["id"] for r in rows],choices=choices,wall_s=time.perf_counter()-start,
                predictions={k:{f:v.tolist() for f,v in p.items()} for k,p in pred.items()})


def policy_values(correct,tokens,choices):
    result = {}
    for name, indices in choices.items():
        idx = np.asarray(indices,dtype=int)
        result[name] = np.column_stack([correct[np.arange(len(idx)),:,idx].mean(axis=1),
                                       tokens[np.arange(len(idx)),:,idx].mean(axis=1)])
    return result


def select_validation(model, rows, hidden, gold):
    decision = decisions(model,rows,hidden)
    values = policy_values(*arrays(rows,gold),decision["choices"])
    means = {k:v.mean(axis=0) for k,v in values.items()}
    primary = model["primary_model"]
    families = dict(voc=[c["name"] for c in policy_grid() if c["family"]=="voc" and c["model"]==primary],
                    baseline=[c["name"] for c in policy_grid() if c["family"] in ("fixed","gain","confidence")
                              and (c.get("model")==primary or c["family"]=="fixed")])
    target = means["fixed/384"][0]
    selected, hulls, recipes = {}, {}, {}
    for family, names in families.items():
        eligible = [k for k in names if means[k][0]>=target-1e-12]
        selected[family] = min(eligible,key=lambda k:(means[k][1],-means[k][0],k)) if eligible else min(names,key=lambda k:(-means[k][0],means[k][1],k))
        hulls[family] = upper_hull([(means[k][1],means[k][0],k) for k in names])
        recipes[family] = {str(t):mixture(hulls[family],"tokens",t) for t in (300,400,500,600,700,800)}
    return dict(primary=selected, primary_accuracy_target=float(target),families=families,
                validation_hulls=hulls,frozen_token_recipes=recipes,
                validation_means={k:v.tolist() for k,v in means.items()},
                selection="Validation only; minimum mean full tokens meeting Fixed384 validation accuracy, otherwise best accuracy")
