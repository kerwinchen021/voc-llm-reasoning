"""Show joint quality/cost evidence for already frozen, audited policies.

No policy is fitted or selected. Bootstrap contours summarize the observed
question clusters; they are not posterior probabilities or new experiments.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch, Rectangle
import numpy as np
from scipy.stats import gaussian_kde

from scripts.audit_compare_study import digest
from scripts.external_controls import audit_external_root, values_for_repeats
from scripts.repeated_pilot_model import arrays, decisions, policy_values
from scripts.run_repeated_pilot import prefix_hash
from scripts.analyze_repeated_pilot import audit_seals
from voc_controller.pipeline import read_jsonl
from scripts.draw_evidence_atlas import (ROOT, INK, MUTED, LINE, TEAL, BLUE,
    AMBER, CORAL, PALE, setup, save, AUDIT, RECORDS)


def extract(source):
    import pyarrow.parquet as pq
    pilot, external = source / "repeated-pilot", source / "external-controls"
    pm = json.loads((pilot / "manifest.json").read_text())
    em, lock, roles = audit_external_root(external)
    assert digest(pilot / "manifest.json") == em["pilot_manifest_sha256"]
    rows = read_jsonl(pilot / "evaluation.jsonl")
    for name in ("evaluation.jsonl", "evaluation-hidden.npy", "evaluation-seals.jsonl"):
        key = {"evaluation.jsonl":"evaluation_sha256", "evaluation-hidden.npy":"evaluation_hidden_sha256",
               "evaluation-seals.jsonl":"evaluation_seals_sha256"}[name]
        assert digest(pilot / name) == pm[key]
    assert digest(pilot / "model.json") == pm["model_sha256"]
    assert digest(pilot / "validation-lock.json") == pm["validation_lock_sha256"]
    assert all(prefix_hash(r) == r["prefix_sha256"] for r in rows)
    model = json.loads((pilot / "model.json").read_text())
    pl = json.loads((pilot / "validation-lock.json").read_text())
    hidden = np.load(pilot / "evaluation-hidden.npy")
    choice = decisions(model, rows, hidden)["choices"]
    audit_seals(rows, hidden, read_jsonl(pilot / "evaluation-seals.jsonl"), pm, choice)
    from scripts.repeated_pilot_design import validate_bank
    official = ROOT / "outputs/pinned-gsm8k/train.parquet"
    assert digest(official) == validate_bank()["official_train_sha256"]
    data = pq.read_table(official).to_pylist()
    gold = {}
    for r in rows:
        d = data[int(r["id"].split(":")[-1])]
        assert r["question"] == d["question"]
        gold[r["id"]] = d["answer"].rsplit("####", 1)[1].strip()
    correct, tokens = arrays(rows, gold)
    values = policy_values(correct, tokens, choice)
    selected = {"VoC":values[pl["primary"]["voc"]],
                "Internal control":values[pl["primary"]["baseline"]],
                "Fixed384":values["fixed/384"],
                "DEER":values_for_repeats(roles["evaluation"][lock["primary"]], rows, gold)}
    expected = json.loads((ROOT / "artifacts/repeated-pilot-20261114/run-20261114-rtx3090/analysis/RESULTS.json").read_text())
    for name, key in [("VoC","voc"),("Internal control","internal_baseline"),("DEER","deer")]:
        assert np.allclose(selected[name].mean(0), expected["primary_means"][key], atol=1e-12)
    acts = {"VoC":np.array(choice[pl["primary"]["voc"]]),
            "Internal control":np.array(choice[pl["primary"]["baseline"]])}
    idx = np.arange(len(rows))
    c0 = correct[idx,:,acts["Internal control"]]
    c1 = correct[idx,:,acts["VoC"]]
    outcomes = {"Both correct":int(((c0==1)&(c1==1)).sum()),
                "Both wrong":int(((c0==0)&(c1==0)).sum()),
                "Recovered":int(((c0==0)&(c1==1)).sum()),
                "Regressed":int(((c0==1)&(c1==0)).sum())}
    flows = np.zeros((3,3),dtype=int)
    for a,b in zip(acts["Internal control"], acts["VoC"]): flows[a,b] += 1
    return selected, dict(ids=[r["id"] for r in rows], outcomes=outcomes,
        action_flow=flows.tolist(), choices={k:v.tolist() for k,v in acts.items()},
        per_question={k:v.tolist() for k,v in selected.items()},
        source_manifests={"pilot":digest(pilot/"manifest.json"),"external":digest(external/"manifest.json")})


def heading(fig, title, sub):
    fig.text(.025,.955,title,weight="bold",fontsize=11.2,va="top")
    fig.text(.025,.875,sub,fontsize=7.3,color=MUTED,va="top")


def joint_map(values, out):
    fig = plt.figure(figsize=(6.75,3.3)); heading(fig,"Higher accuracy, fewer tokens: the joint target",
        "Frozen pilot policies  /  96 questions × 2 repeats  /  full output cost")
    ax = fig.add_axes([.11,.21,.56,.55])
    target = values["Internal control"].mean(0)
    ax.set(xlim=(500,630),ylim=(75.45,78.55),xlabel="Full generated tokens / question",ylabel="Accuracy (%)")
    ax.add_patch(Rectangle((500,target[0]*100),target[1]-500,78.55-target[0]*100,
                           color=TEAL,alpha=.09,lw=0))
    ax.axhline(target[0]*100,color=BLUE,lw=.8,ls=(0,(3,3)),alpha=.6)
    ax.axvline(target[1],color=BLUE,lw=.8,ls=(0,(3,3)),alpha=.6)
    ax.text(504,78.32,"DESIRED REGION",color=TEAL,size=7,weight="bold")
    ax.text(504,78.07,"Above 77.60% and below 591.72 tokens",color=TEAL,size=6.6)
    palette = {"VoC":TEAL,"Internal control":BLUE,"DEER":AMBER,"Fixed384":MUTED}
    offsets={"VoC":(0,14),"Internal control":(9,9),"DEER":(0,-20),"Fixed384":(0,-21)}
    for name,v in values.items():
        a,t = v.mean(0); c=palette[name]
        ax.scatter(t,100*a,s=57 if name=="VoC" else 35,c=c,marker="D" if name=="VoC" else "o",
                   edgecolors="white",linewidth=.8,zorder=5)
        dx,dy=offsets[name]
        ax.annotate(name,(t,100*a),xytext=(dx,dy),textcoords="offset points",ha="left" if dx else "center",
                    color=c,size=7,weight="bold")
    ax.grid(color=LINE,lw=.4,alpha=.45);ax.set_axisbelow(True)
    fig.text(.72,.73,"VoC vs internal control",weight="bold",size=8.1)
    fig.text(.72,.61,"9.53%",color=TEAL,size=22,weight="bold")
    fig.text(.72,.55,"fewer full tokens",color=MUTED,size=8)
    fig.text(.72,.40,"−0.52 pp",color=CORAL,size=18,weight="bold")
    fig.text(.72,.34,"accuracy difference",color=MUTED,size=8)
    fig.text(.72,.23,"Joint target\nnot yet reached",color=CORAL,size=8.5,weight="bold",linespacing=1.4)
    fig.text(.025,.04,"Means only here; the companion contour figure shows paired uncertainty. The shaded region is a goal, not a result.",size=7,color=MUTED)
    save(fig,out,"01-joint-target",{k:v.mean(0).tolist() for k,v in values.items()})


def contours(values, out):
    n = len(values["VoC"])
    bootstrap = np.random.default_rng(20261114).integers(0,n,(2000,n))
    fig = plt.figure(figsize=(6.75,3.7)); heading(fig,"Does the paired evidence support both improvements?",
        "Question-clustered bootstrap  /  2,000 resamples  /  both repeats retained together")
    records={}
    for j,(name,color) in enumerate([("Internal control",BLUE),("DEER",AMBER),("Fixed384",MUTED)]):
        delta=values["VoC"]-values[name]
        draws=delta[bootstrap].mean(1)*np.array([100,-1])
        mean=delta.mean(0)*np.array([100,-1])
        # Standardize only for stable density computation; axes retain physical units.
        center=draws.mean(0);scale=draws.std(0)
        kde=gaussian_kde(((draws-center)/scale).T,bw_method="scott")
        limits=[(-10,10),(-110,170)]
        xx,yy=np.meshgrid(np.linspace(*limits[0],220),np.linspace(*limits[1],240))
        grid=np.array([xx.ravel(),yy.ravel()]).T
        z=kde(((grid-center)/scale).T).reshape(xx.shape)
        ranked=np.sort(z.ravel())[::-1]; cumulative=np.cumsum(ranked)/ranked.sum()
        levels=[float(ranked[np.searchsorted(cumulative,mass)]) for mass in (.95,.50)]
        ax=fig.add_axes([.105+j*.30,.265,.255,.475])
        ax.set(xlim=limits[0],ylim=limits[1])
        ax.add_patch(Rectangle((0,0),10,170,facecolor=TEAL,alpha=.08,lw=0))
        ax.contourf(xx,yy,z,levels=[levels[0],levels[1],float(z.max())*1.001],colors=[color,color],alpha=.12)
        cs=ax.contour(xx,yy,z,levels=levels,colors=[color,color],linewidths=[.85,1.3])
        ax.clabel(cs,fmt={levels[0]:"95%",levels[1]:"50%"},fontsize=6.2,inline=True)
        ax.axvline(0,color=INK,lw=.65);ax.axhline(0,color=INK,lw=.65)
        ax.scatter(*mean,s=33,c=TEAL,edgecolors="white",linewidth=.6,zorder=6)
        ax.set_title("VoC − "+name,fontsize=8.1,loc="left",pad=9,weight="bold")
        ax.set_xlabel("Accuracy change (pp)",fontsize=7)
        if j==0: ax.set_ylabel("Full tokens saved / question",fontsize=7)
        else: ax.tick_params(labelleft=False)
        ax.set_xticks([-10,0,10]);ax.set_yticks([-100,0,100]);ax.tick_params(labelsize=7)
        fig.text(.105+j*.30,.14,f"{mean[0]:+.2f} pp  ·  {mean[1]:+.1f} tokens",size=7.2,weight="bold",color=color)
        records[name]=dict(mean=mean.tolist(),ci95=np.quantile(draws,[.025,.975],axis=0).T.tolist(),
            bootstrap_samples=2000,density="Gaussian KDE, Scott bandwidth",contour_masses=[.95,.5],
            note="Descriptive joint bootstrap density; not a posterior or simultaneous confidence set.")
    fig.text(.025,.045,"Upper-right shading marks improvement on both endpoints. Contour labels are bootstrap mass, not probability of superiority.",size=6.9,color=MUTED)
    save(fig,out,"02-paired-contours",records)


def ribbon(ax,x0,x1,y0,y1,h,color):
    verts=[(x0,y0),(x0+.34,y0),(x1-.34,y1),(x1,y1),(x1,y1+h),
           (x1-.34,y1+h),(x0+.34,y0+h),(x0,y0+h),(x0,y0)]
    codes=[MPath.MOVETO,*([MPath.CURVE4]*3),MPath.LINETO,*([MPath.CURVE4]*3),MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts,codes),facecolor=color,alpha=.28,edgecolor="none"))


def decisions_figure(detail,out):
    flow=np.array(detail["action_flow"]); counts=detail["outcomes"]
    fig=plt.figure(figsize=(6.75,3.35));heading(fig,"Where the savings come from—and what changes in answers",
        "Internal control → VoC  /  the same 96 questions and shared action outcomes")
    ax=fig.add_axes([.035,.20,.43,.52]);ax.set(xlim=(0,3),ylim=(-3,120));ax.axis("off")
    colors=[TEAL,AMBER,BLUE];names=["STOP","256","384"]
    left=flow.sum(1);right=flow.sum(0);gap=7
    left_y=np.r_[0,np.cumsum(left[:-1])+np.arange(1,3)*gap]
    right_y=np.r_[0,np.cumsum(right[:-1])+np.arange(1,3)*gap]
    used0=np.zeros(3);used1=np.zeros(3)
    for i in range(3):
        for j in range(3):
            h=flow[i,j]
            if h:
                ribbon(ax,.66,2.23,left_y[i]+used0[i],right_y[j]+used1[j],h,colors[j])
                used0[i]+=h;used1[j]+=h
    for x,ys,ns in [(.52,left_y,left),(2.23,right_y,right)]:
        for k,(y,n) in enumerate(zip(ys,ns)):
            if n: ax.add_patch(Rectangle((x,y),.14,n,color=colors[k],lw=0))
            ax.text(x-.08 if x<1 else x+.22,y+n/2,f"{names[k]} · {n}",ha="right" if x<1 else "left",va="center",size=7,color=colors[k])
    fig.text(.05,.755,"a  Decisions · 96 questions",weight="bold",size=8.4)
    fig.text(.103,.16,"Internal control",size=7.2,color=MUTED,ha="center")
    fig.text(.376,.16,"VoC",size=7.2,color=MUTED,ha="center")
    fig.text(.54,.755,"b  Answers · 192 paired repeats",weight="bold",size=8.4)
    labels=["Both correct","Both wrong","Recovered","Regressed"]
    colors2=[BLUE,"#A4B3C3",TEAL,CORAL]
    b=fig.add_axes([.66,.27,.28,.39]);b.set(xlim=(0,155),ylim=(-.6,3.6));b.invert_yaxis()
    for i,(label,c) in enumerate(zip(labels,colors2)):
        b.barh(i,counts[label],color=c,height=.54)
        b.text(-4,i,label,ha="right",va="center",size=7.3,color=c)
        b.text(counts[label]+3,i,str(counts[label]),va="center",size=7.6,weight="bold",color=c)
    b.set_xticks([0,50,100,150]);b.tick_params(axis="x",labelsize=6.5,length=2);b.set_yticks([])
    b.spines[["left","top","right"]].set_visible(False)
    net=counts["Recovered"]-counts["Regressed"]
    fig.text(.54,.145,f"{counts['Recovered']} recovered − {counts['Regressed']} regressed = {net:+d} correct answer",color=CORAL,size=7.6,weight="bold")
    fig.text(.025,.04,"Ribbon width counts questions; answer bars count repetitions. Token savings do not by themselves imply improved correctness.",size=7,color=MUTED)
    save(fig,out,"03-decision-consequences",detail)


def main():
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);setup()
    values,detail=extract(a.source)
    joint_map(values,a.output);contours(values,a.output);decisions_figure(detail,a.output)
    for name,value in [("QUESTION_VALUES",detail),("PLOTTED_DATA",RECORDS),("FIGURE_QA",AUDIT)]:
        (a.output/f"{name}.json").write_text(json.dumps(value,indent=2)+"\n")
    provenance=dict(created_utc=datetime.now(timezone.utc).isoformat(),
        script_sha256=digest(Path(__file__)),source_manifests=detail["source_manifests"],
        new_experiments=False,policy_selection=False,bootstrap_seed=20261114,
        outputs={p.name:digest(p) for p in sorted(a.output.iterdir()) if p.is_file()})
    (a.output/"PROVENANCE.json").write_text(json.dumps(provenance,indent=2)+"\n")
    assert not any(x["text_outside_canvas"] for x in AUDIT),AUDIT
    print(json.dumps(dict(plots=len(AUDIT),outcomes=detail["outcomes"],action_flow=detail["action_flow"])))

if __name__=="__main__": main()
