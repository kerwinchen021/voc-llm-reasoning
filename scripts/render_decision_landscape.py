"""Four evidence-rich figures from sealed, already exposed pilot measurements.

The parameter surface is an explicitly post-hoc diagnostic replay, not model
selection, new generation, or prospective confirmation. Each grid cell uses
recorded action outcomes. No smoothing is applied to the measured cells.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pyarrow.parquet as pq

from scripts.audit_compare_study import digest, require
from scripts.draw_evidence_atlas import ROOT, INK, MUTED, LINE, TEAL, BLUE, AMBER, CORAL, setup, save, AUDIT, RECORDS
from scripts.render_quality_evidence import extract
from scripts.repeated_pilot_model import arrays, decisions, policy_values, policy_grid
from voc_controller.pipeline import read_jsonl


def canvas(title, subtitle, height=3.8):
    fig = plt.figure(figsize=(6.75, height), facecolor="white")
    fig.text(.025,.965,title,fontsize=11,weight="bold",va="top")
    fig.text(.025,.897,subtitle,fontsize=7.3,color=MUTED,va="top")
    return fig


def panel(ax, title):
    ax.set_title(title,loc="left",weight="bold",fontsize=8.3,pad=10)
    ax.tick_params(labelsize=7,length=2)
    ax.grid(color=LINE,lw=.4,alpha=.4)
    ax.set_axisbelow(True)


def footer(fig, text):
    fig.text(.025,.025,text,fontsize=6.8,color=MUTED,va="bottom",linespacing=1.3)


def load(source):
    values, detail = extract(source)  # Existing manifest, seal, gold and replay audit.
    root=source/"repeated-pilot"
    rows=read_jsonl(root/"evaluation.jsonl")
    official=pq.read_table(ROOT/"outputs/pinned-gsm8k/train.parquet").to_pylist()
    gold={r["id"]:official[int(r["id"].split(":")[-1])]["answer"].rsplit("####",1)[1].strip() for r in rows}
    c,t=arrays(rows,gold)
    model=json.loads((root/"model.json").read_text())
    d=decisions(model,rows,np.load(root/"evaluation-hidden.npy",allow_pickle=False))
    return values,detail,rows,c,t,d,model


def landscape(values, c, t, decision, out):
    fig=canvas("A policy mean hides both alternatives and expensive questions",
        "96 held-out questions × 2 repeats  |  frozen primary policies; complete output costs",3.8)
    a=fig.add_axes([.09,.22,.40,.52]); b=fig.add_axes([.63,.22,.34,.52])
    panel(a,"a  The measured policy landscape"); panel(b,"b  Question-level cost distribution")
    allv=policy_values(c,t,decision["choices"])
    families={"voc":(TEAL,"o"),"gain":(BLUE,"^"),"confidence":(AMBER,"s")}
    points={}
    for family,(color,marker) in families.items():
        names=[p["name"] for p in policy_grid() if p["family"]==family and p.get("model")=="numeric"]
        m=np.array([allv[k].mean(0) for k in names]); points[family]=dict(names=names,means=m.tolist())
        a.scatter(m[:,1],m[:,0]*100,s=17,color=color,marker=marker,alpha=.35,edgecolors="none")
    fixed=np.array([allv[f"fixed/{cap}"].mean(0) for cap in (128,256,384)])
    a.scatter(fixed[:,1],fixed[:,0]*100,marker="x",color=MUTED,s=25,lw=1)
    ref=values["Internal control"].mean(0)
    a.axhline(ref[0]*100,color=BLUE,ls=(0,(3,3)),lw=.75,alpha=.65)
    a.axvline(ref[1],color=BLUE,ls=(0,(3,3)),lw=.75,alpha=.65)
    a.add_patch(Rectangle((300,ref[0]*100),ref[1]-300,100-ref[0]*100,color=TEAL,alpha=.06,lw=0))
    palette={"VoC":TEAL,"Internal control":BLUE,"Fixed384":MUTED,"DEER":AMBER}
    offsets={"VoC":(-17,-21),"Internal control":(-51,17),"Fixed384":(8,-15),"DEER":(5,-18)}
    for name,v in values.items():
        q,tok=v.mean(0); color=palette[name]
        a.scatter(tok,100*q,s=54,c=color,marker="D" if name=="VoC" else "o",edgecolors="white",lw=.8,zorder=5)
        a.annotate(name,(tok,100*q),xytext=offsets[name],textcoords="offset points",fontsize=7,color=color,
            weight="bold",arrowprops=dict(arrowstyle="-",color=color,lw=.5),zorder=6)
    a.set(xlim=(315,640),ylim=(68,80.3),xlabel="Mean full tokens / question",ylabel="Accuracy (%)")
    a.text(326,79.2,"Joint-improvement region",color=TEAL,fontsize=6.8)
    handles=[Line2D([],[],color=color,marker=marker,ls="",ms=4,label="VoC" if family=="voc" else family.title()) for family,(color,marker) in families.items()]
    handles.append(Line2D([],[],color=MUTED,marker="x",ls="",ms=4,label="Fixed"))
    a.legend(handles=handles,loc="lower right",frameon=False,fontsize=6.5,handletextpad=.3)
    cost_records={}
    for i,name in enumerate(["VoC","Internal control","Fixed384","DEER"]):
        x=values[name][:,1]; col=palette[name]
        # Display rank-stable jitter, independent of outcome/cost values.
        jitter=np.random.default_rng(20261122+i).uniform(-.12,.12,len(x))
        b.scatter(x,i+jitter,s=9,color=col,alpha=.26,linewidths=0)
        q=np.quantile(x,[.1,.25,.5,.75,.9])
        b.plot(q[[0,4]],[i+.23]*2,color=col,lw=.8)
        b.plot(q[[1,3]],[i+.23]*2,color=col,lw=4,solid_capstyle="butt",alpha=.4)
        b.plot(q[2],i+.23,"|",color=col,ms=8,mew=1.2)
        b.plot(x.mean(),i+.23,"D",color=col,ms=3.5,mec="white",mew=.4)
        cost_records[name]=dict(question_costs=x.tolist(),quantiles10_25_50_75_90=q.tolist(),mean=float(x.mean()))
    b.set(xscale="log",xlim=(220,5000),ylim=(3.7,-.55),yticks=range(4),yticklabels=["VoC","Gain control","Fixed384","DEER"],xlabel="Full tokens / question (log scale)")
    b.set_xticks([300,600,1200,2400,4800],labels=["300","600","1.2k","2.4k","4.8k"])
    b.minorticks_off(); b.grid(axis="y",visible=False)
    footer(fig,"a  Faint markers: predeclared numeric-policy grid, shown descriptively; large markers: validation-frozen primaries.\n"
        "b  Each dot averages two repeats. Thick span: quartiles; thin span: 10–90%; tick: median; diamond: mean. All tails retained.")
    save(fig,out,"01-joint-target",dict(policy_grid=points,primary={k:v.mean(0).tolist() for k,v in values.items()},cost_distribution=cost_records))


def replay_surface(rows,c,t,decision):
    pred={k:np.array(v) for k,v in decision["predictions"]["numeric"].items()}
    prices=np.linspace(0,.6,61); margins=np.linspace(-.15,.15,61)
    acc=np.zeros((61,61)); cost=acc.copy(); stop=acc.copy()
    terminal=np.array([r["prefix_finish"]!="length" for r in rows]); idx=np.arange(len(rows))
    g=pred["gain"]; dt=(pred["tokens"]-pred["tokens"][:,0,None])/1024
    for i,tau in enumerate(margins):
        for j,price in enumerate(prices):
            u=g-price*dt-tau*np.array([0,1,1]); a=np.argmax(u,axis=1); a[terminal]=0
            acc[i,j]=100*c[idx,:,a].mean();cost[i,j]=t[idx,:,a].mean();stop[i,j]=(a==0).mean()
    # The extended family reduces exactly to both original frozen families.
    for price in (0,.01,.025,.04,.08,.15,.3,.6):
        a=np.argmax(g-price*dt,axis=1);a[terminal]=0
        require(np.array_equal(a,decision["choices"][f"voc/numeric/{price:g}"]),"VoC axis replay failed")
    for tau in (-.15,-.08,-.04,0,.04,.08,.15):
        a=np.argmax(g-tau*np.array([0,1,1]),axis=1);a[terminal]=0
        require(np.array_equal(a,decision["choices"][f"gain/numeric/{tau:g}"]),"Gain axis replay failed")
    return prices,margins,acc,cost,stop


def surfaces(rows,c,t,decision,values,out):
    lam,tau,acc,cost,stop=replay_surface(rows,c,t,decision)
    ref=values["Internal control"].mean(0)
    mask=(acc>ref[0]*100+1e-10)&(cost<ref[1]-1e-10)
    fig=canvas("How the stopping margin and token price reshape decisions",
        "Post-hoc response surface  |  one frozen predictor; 3,721 exact recorded-action replays",4.2)
    cmap1=LinearSegmentedColormap.from_list("accuracy",["#F5E3CF","#EDF2EA","#9DCEC0","#126A64"])
    cmap2=LinearSegmentedColormap.from_list("cost",["#EEF2F8","#ADC5DD","#5D87AE","#273F67"])
    for j,(z,cmap,title,label) in enumerate([(acc,cmap1,"a  Accuracy response","Accuracy (%)"),(cost,cmap2,"b  Complete-cost response","Full tokens / question")]):
        ax=fig.add_axes([.095+j*.47,.32,.365,.43]);panel(ax,title)
        # Cell colors are exact values; contour lines interpolate boundaries only.
        m=ax.pcolormesh(lam,tau,z,cmap=cmap,shading="nearest",rasterized=False)
        levels=np.arange(72,81,2) if j==0 else np.arange(350,601,50)
        levels=sorted(set(v for v in levels if z.min()<v<z.max()))
        if levels:
            cs=ax.contour(lam,tau,z,levels=levels,colors="white",linewidths=.8,alpha=.9)
            ax.clabel(cs,fmt="%g",fontsize=6.7,inline=True)
        if mask.any() and not mask.all():
            ax.contour(lam,tau,mask.astype(float),levels=[.5],colors=CORAL,linewidths=.9,linestyles="--")
        ax.scatter(.15,0,marker="D",c=CORAL,s=40,edgecolor="white",lw=.8,zorder=6)
        ax.scatter(0,-.04,marker="*",c=AMBER,s=74,edgecolor="white",lw=.7,zorder=6,clip_on=False)
        ax.set(xlim=(0,.6),ylim=(-.15,.15),xticks=[0,.15,.3,.45,.6],yticks=[-.15,0,.15],xlabel=r"Token price $\lambda$",ylabel=r"Continuation margin $\tau$" if j==0 else "")
        ax.grid(False)
        cb=fig.colorbar(m,cax=fig.add_axes([.095+j*.47,.175,.365,.027]),orientation="horizontal")
        cb.ax.tick_params(labelsize=6.6,length=2);cb.set_label(label,fontsize=7,labelpad=1)
    fig.legend(handles=[Line2D([],[],marker="D",c=CORAL,ls="",label="Frozen VoC (0.15, 0)"),
        Line2D([],[],marker="*",c=AMBER,ls="",ms=8,label="Frozen gain control (0, −0.04)")],
        loc="center",bbox_to_anchor=(.52,.83),ncol=2,frameon=False,fontsize=7,columnspacing=5)
    footer(fig,"Color cells are exact replays; contours only connect grid boundaries. Dashed coral outlines any joint-improvement cells.\n"
        "Exploratory sensitivity only: no new model selection, generation, smoothing, or confirmation on these exposed questions.")
    record=dict(prices=lam.tolist(),margins=tau.tolist(),accuracy_percent=acc.tolist(),full_tokens=cost.tolist(),stop_fraction=stop.tolist(),
        joint_improvement_cells=int(mask.sum()),total_cells=int(mask.size),axis_replays_verified=True,
        primary=[float(acc[30,15]),float(cost[30,15])],policy_selection=False,prospective=False)
    require(np.allclose(record["primary"],[values["VoC"][:,0].mean()*100,values["VoC"][:,1].mean()]),"Primary grid mismatch")
    save(fig,out,"02-paired-contours",record)


def consequences(values,detail,rows,c,t,out):
    a0=np.array(detail["choices"]["Internal control"]);a1=np.array(detail["choices"]["VoC"])
    i=np.arange(len(rows)); q0=c[i,:,a0];q1=c[i,:,a1]
    saving=values["Internal control"][:,1]-values["VoC"][:,1]; gain=(q1-q0).mean(1)
    order=np.argsort(-saving,kind="stable"); changed=np.where((q0!=q1).any(1))[0]
    fig=canvas("Which questions save tokens, and which answers change?",
        "Paired internal-control → VoC comparison  |  all 96 questions and every discordant answer",4.3)
    ax=fig.add_axes([.095,.52,.86,.23]);panel(ax,"a  Full-token saving for every question")
    colors=np.where(gain>0,TEAL,np.where(gain<0,CORAL,"#9AAFC3"))
    ax.bar(np.arange(96),saving[order],color=colors[order],width=.9,lw=0)
    ax.axhline(0,color=INK,lw=.7)
    ax.set(xlim=(-1,96),xticks=[0,23,47,71,95],xticklabels=["1","24","48","72","96"],xlabel="Question rank by realized token saving (display order only)",ylabel="Tokens saved")
    ax.text(63,-165,"65 questions: identical plans and costs",ha="center",color=MUTED,fontsize=7)
    ax.legend(handles=[Patch(color=TEAL,label="Net correctness gain"),Patch(color=CORAL,label="Net correctness loss"),Patch(color="#9AAFC3",label="No net change")],frameon=False,fontsize=6.5,ncol=3,loc="upper right")
    b=fig.add_axes([.16,.16,.34,.205]);panel(b,"b  Every correctness-changing question")
    labs=[]; discordant=[]
    for k,j in enumerate(changed):
        before=q0[j].mean();after=q1[j].mean();col=TEAL if after>before else CORAL
        b.plot([100*before,100*after],[k,k],color=col,lw=2)
        b.scatter(100*before,k,marker="o",facecolors="white",edgecolors=BLUE,s=25,zorder=4)
        b.scatter(100*after,k,marker="D",c=col,s=23,zorder=5)
        labs.append("Q"+detail["ids"][j].split(":")[-1])
        discordant.append(dict(id=detail["ids"][j],correct_before=q0[j].tolist(),correct_after=q1[j].tolist(),full_tokens_saved=float(saving[j])))
    b.set(ylim=(len(changed)-.4,-.6),yticks=range(len(changed)),yticklabels=labs,xticks=[0,50,100],xlim=(-5,105),xlabel="Two-repeat correctness (%)")
    d=fig.add_axes([.68,.16,.27,.205]);panel(d,"c  What makes up the saving?")
    component=np.zeros((96,2))
    for j,row in enumerate(rows):
        for rep in row["rollouts"]:
            component[j,0]+=(len(rep[a0[j]]["reason_ids"])-len(rep[a1[j]]["reason_ids"]))/len(row["rollouts"])
            component[j,1]+=(len(rep[a0[j]]["final_ids"])-len(rep[a1[j]]["final_ids"]))/len(row["rollouts"])
    require(np.allclose(component.sum(1),saving),"Token-component mismatch")
    rng=np.random.default_rng(20261122);boot=rng.integers(0,96,(2000,96));draws=component[boot].mean(1)
    for j,(label,col) in enumerate([("Reasoning",TEAL),("Final answer",AMBER)]):
        m=component[:,j].mean();lo,hi=np.quantile(draws[:,j],[.025,.975])
        d.barh(j,m,height=.4,color=col,alpha=.3);d.plot([lo,hi],[j,j],color=col,lw=1.2);d.plot(m,j,"o",color=col,ms=4)
        d.annotate(f"{m:+.1f}",(m,j),xytext=(0,9),textcoords="offset points",ha="center",color=col,fontsize=7)
    d.axvline(0,color=INK,lw=.7);d.set(yticks=[0,1],yticklabels=["Reasoning","Final answer"],ylim=(1.65,-.65),xlabel="Mean tokens saved / question")
    footer(fig,"b  Open circle: gain control; diamond: VoC. Question IDs link to the archived cases; all five discordant repeats are retained.\n"
        "c  Shared prefix cancels. Whiskers: 95% question-bootstrap intervals; final-answer changes can offset shorter reasoning.")
    save(fig,out,"03-decision-consequences",dict(ids=detail["ids"],display_order=order.tolist(),token_saving=saving.tolist(),correctness_gain=gain.tolist(),
        discordant_questions=discordant,component_saving=component.tolist(),component_ci95=np.quantile(draws,[.025,.975],axis=0).T.tolist(),outcome_counts=detail["outcomes"]))


def diagnostics(c,decision,detail,out):
    # One prespecified action throughout this figure avoids mixing two predictions.
    predicted=np.array(decision["predictions"]["numeric"]["gain"])[:,2]
    observed=(c[:,:,2]-c[:,:,0]).mean(1)
    order=np.argsort(-predicted,kind="stable");k=np.arange(97)
    captured=np.r_[0,np.cumsum(observed[order])]
    random=k*observed.mean();oracle=np.r_[0,np.cumsum(np.sort(observed)[::-1])]
    bins=np.array_split(np.argsort(predicted,kind="stable"),4);stats=[]
    rng=np.random.default_rng(20261122)
    for b in bins:
        means=observed[b][rng.integers(0,len(b),(2000,len(b)))].mean(1)
        stats.append(dict(ids=[detail["ids"][j] for j in b],n=len(b),predicted=float(predicted[b].mean()),
            observed=float(observed[b].mean()),ci95=np.quantile(means,[.025,.975]).tolist()))
    fig=canvas("Can the predictor identify when more reasoning helps?",
        "Frozen numeric head  |  cap 384 versus STOP  |  descriptive diagnosis on 96 exposed questions",3.8)
    a=fig.add_axes([.10,.23,.36,.51]);b=fig.add_axes([.60,.23,.36,.51])
    panel(a,"a  Predicted versus realized gain");panel(b,"b  Which continuations help?")
    a.axhline(0,color=INK,lw=.7)
    jitter=rng.uniform(-.012,.012,96)
    color=np.where(observed>0,TEAL,np.where(observed<0,CORAL,"#9AAFC3"))
    a.scatter(100*predicted,100*(observed+jitter),c=color,s=13,alpha=.45,edgecolor="none")
    for z in stats:
        y=z["observed"]*100;lo,hi=np.array(z["ci95"])*100;x=z["predicted"]*100
        a.plot([x,x],[lo,hi],color=INK,lw=1)
        a.scatter(x,y,marker="D",c=INK,s=35,edgecolor="white",lw=.7,zorder=5)
    a.set(xlabel="Predicted correctness gain (pp)",ylabel="Realized correctness gain (pp)",ylim=(-107,107),yticks=[-100,-50,0,50,100])
    a.text(.03,.95,"Dots: individual questions\nDiamonds: 4 bins × 24 questions",transform=a.transAxes,va="top",fontsize=6.6,color=MUTED)
    b.plot(k,oracle,color=AMBER,lw=1.2,ls=(0,(3,2)),label="Hindsight ceiling")
    b.plot(k,random,color=MUTED,lw=1,ls=":",label="Random order (expected)")
    b.plot(k,captured,color=TEAL,lw=1.65,label="Predicted gain order")
    b.fill_between(k,captured,random,where=captured>=random,color=TEAL,alpha=.13,interpolate=True)
    b.fill_between(k,captured,random,where=captured<random,color=CORAL,alpha=.13,interpolate=True)
    for q in [24,48,72,96]:b.scatter(q,captured[q],s=18,c=TEAL,edgecolor="white",lw=.5,zorder=5)
    b.axhline(0,color=INK,lw=.7)
    b.set(xlim=(0,96),xticks=[0,24,48,72,96],xlabel="Questions assigned cap 384, ranked by score",ylabel="Net additional correct answers\n(two-repeat question means)")
    b.legend(frameon=False,fontsize=6.4,loc="lower right",handlelength=2)
    footer(fig,"a  Bin intervals bootstrap questions, retaining both repeats; vertical jitter only separates overlapping dots.\n"
        "b  Signed gains include spoiled answers. Hindsight sorts observed outcomes and is not deployable. No cutoff is selected here.")
    save(fig,out,"04-controller-diagnostics",dict(ids=detail["ids"],predicted_gain=predicted.tolist(),observed_gain=observed.tolist(),
        calibration=stats,ranking=order.tolist(),captured_net_correct=captured.tolist(),expected_random=random.tolist(),hindsight_ceiling=oracle.tolist(),policy_selection=False))


def main():
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);setup()
    values,detail,rows,c,t,d,model=load(a.source)
    landscape(values,c,t,d,a.output);surfaces(rows,c,t,d,values,a.output)
    consequences(values,detail,rows,c,t,a.output);diagnostics(c,d,detail,a.output)
    for name,v in [("PLOTTED_DATA",RECORDS),("FIGURE_QA",AUDIT),("QUESTION_VALUES",detail)]:
        (a.output/f"{name}.json").write_text(json.dumps(v,indent=2)+"\n")
    require(not any(r["text_outside_canvas"] for r in AUDIT),"Text outside canvas; inspect figure QA")
    (a.output/"PROVENANCE.json").write_text(json.dumps(dict(created_utc=datetime.now(timezone.utc).isoformat(),
        script_sha256=digest(Path(__file__)),source_manifests=detail["source_manifests"],new_generations=False,policy_selection=False,
        explanation="Response surface is post-hoc action replay; all policy and predictor parameters remain frozen.",
        files={p.name:digest(p) for p in sorted(a.output.iterdir()) if p.is_file()}),indent=2)+"\n")
    print(json.dumps(dict(figures=len(AUDIT),qa=AUDIT,joint_improvement_cells=RECORDS["02-paired-contours"]["joint_improvement_cells"]),indent=2))


if __name__=="__main__":main()
