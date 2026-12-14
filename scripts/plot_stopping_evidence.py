"""Compact vector figures from the audited 512-question stopping study."""
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import PercentFormatter
import numpy as np

from scripts.audit_compare_study import digest
from scripts.paired_flip_stopping import upper_hull

SOURCE=Path("artifacts/paired-flip-stopping-20261113")
OUT=SOURCE/"figures-refined"
BLUE="#3465a4";TEAL="#087f8c";ORANGE="#d58a32";GREY="#9ba9b5";INK="#233242";RED="#ba4b52"


def setup():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"axes.labelsize":8.5,
                         "axes.titlesize":9,"axes.titleweight":"bold","axes.labelcolor":INK,
                         "text.color":INK,"xtick.color":INK,"ytick.color":INK,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "axes.edgecolor":"#ccd4da","axes.linewidth":.65,
                         "grid.color":"#e8edf1","grid.linewidth":.55,
                         "pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"none"})


def save(fig,name):
    for ext in ("pdf","svg","png"):
        path=OUT/(name+"."+ext)
        fig.savefig(path,dpi=300,bbox_inches="tight",pad_inches=.035,facecolor="white")
        if ext=="svg":path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines())+"\n")
    plt.close(fig)


def base(ax,title):
    ax.set_title(title,loc="left",pad=10)
    ax.grid(axis="y");ax.set_axisbelow(True);ax.tick_params(length=3,width=.6,labelsize=8)


def load_rows(name):
    with (SOURCE/name).open() as f:return list(csv.DictReader(f))


def architecture():
    fig,ax=plt.subplots(figsize=(7.1,3.05));ax.set(xlim=(0,10),ylim=(0,4.1));ax.axis("off")
    def box(x,y,w,h,title,sub,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.08,rounding_size=0.08",ec=color,lw=.9,fc=color+"10"))
        ax.text(x+w/2,y+h*.68,title,ha="center",va="center",size=7.1,weight="bold",color=color)
        ax.text(x+w/2,y+h*.28,sub,ha="center",va="center",size=6.3,linespacing=1.2)
    def arrow(a,b,color=GREY,rad=0):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=8,lw=.9,color=color,connectionstyle=f"arc3,rad={rad}"))
    ax.text(0,3.93,"a   OFFLINE: paired supervision and independent validation",size=9,weight="bold")
    box(.10,2.48,1.45,.94,"Same prefix","Question + exact\nreasoning tokens",BLUE)
    box(2.06,3.03,1.5,.63,"STOP","Complete answer",TEAL)
    box(2.06,2.13,1.5,.63,"CONTINUE","Reason + answer",ORANGE)
    arrow((1.63,3),(1.98,3.33));arrow((1.63,2.72),(1.98,2.44))
    box(4.12,2.48,1.62,.94,"Paired outcomes","Rescue / spoil\nFull output tokens",TEAL)
    arrow((3.64,3.33),(4.04,3.07));arrow((3.64,2.44),(4.04,2.73))
    box(6.31,2.48,1.39,.94,"Fit heads","320 training\nquestions",BLUE)
    arrow((5.82,2.95),(6.23,2.95))
    box(8.26,2.48,1.55,.94,"Lock policy","192 validation\nquestions",BLUE)
    arrow((7.78,2.95),(8.18,2.95))
    ax.axhline(1.91,color="#dce4e9",lw=.75)
    ax.text(0,1.65,"b   ONLINE: use only the observed prefix",size=9,weight="bold")
    box(.10,.37,1.45,.94,"Current state","Causal prefix\nfeatures",BLUE)
    box(2.06,.37,2.01,.94,"Incremental value",r"$\hat r_b-\hat d_b-\lambda\,\widehat{\Delta T}_b/1024$",TEAL)
    arrow((1.63,.84),(1.98,.84))
    box(4.66,.37,1.45,.94,"Decision","Frozen cap\nand threshold",BLUE)
    arrow((4.15,.84),(4.58,.84))
    box(6.73,.92,1.3,.58,"STOP","Finalize",TEAL)
    box(6.73,.10,1.3,.58,"CONTINUE","Next chunk",ORANGE)
    arrow((6.19,1.0),(6.65,1.2));arrow((6.19,.61),(6.65,.38))
    box(8.57,.58,1.22,.72,"Score","512 evaluation\nquestions",INK)
    arrow((8.11,1.2),(8.49,1.07));arrow((8.11,.38),(8.49,.72))
    ax.text(3.95,.02,"Continuation re-enters the same stopping rule at the next checkpoint.",ha="center",va="top",size=7.1,color="#637585")
    save(fig,"architecture")


def draw():
    setup();OUT.mkdir(exist_ok=True)
    result=json.loads((SOURCE/"RESULTS.json").read_text())
    selected=load_rows("measurements.csv");all_b=load_rows("all-baselines.csv")
    groups=[([r for r in selected if r["voc"]=="True"],TEAL,"o","Paired VoC","-"),
            ([r for r in selected if r["baseline"]=="True"],BLUE,"s","Selected baselines","--"),
            (all_b,GREY,".","Full grid (post hoc)",":")]
    fig,(a,b)=plt.subplots(1,2,figsize=(7.1,2.85),gridspec_kw={"width_ratios":[1.08,1]})
    fig.subplots_adjust(wspace=.42,bottom=.24,top=.86)
    base(a,"a   Measured accuracy-cost frontier")
    for rows,color,marker,label,ls in reversed(groups):
        points=[(float(r["full_tokens"]),float(r["accuracy"]),r["policy"]) for r in rows]
        a.scatter([p[0] for p in points],[p[1] for p in points],color=color,marker=marker,s=18 if marker!="." else 8,alpha=.82,lw=.4,zorder=2)
        hull=upper_hull(points);x,y,_=zip(*hull)
        a.plot(x,y,color=color,lw=1.55,ls=ls,label=label,zorder=3)
    a.set(xlabel="Full output tokens / question",ylabel="Answer accuracy",ylim=(.69,.812),xlim=(350,880))
    a.yaxis.set_major_formatter(PercentFormatter(1,decimals=0));a.set_xticks([400,600,800])
    a.axvline(600,color="#d7dfe5",lw=.7,ls="--")
    a.legend(loc="lower right",frameon=False,fontsize=6.8,handlelength=2,borderaxespad=.2)
    base(b,"b   Accuracy gain at equal tokens")
    b.axhline(0,color=INK,lw=.8)
    for field,color,ls,label in (("matched",TEAL,"-","Selected baselines"),("all_baseline_stress",GREY,":","Full grid (post hoc)")):
        points=[r for r in result[field] if r["match"]=="tokens" and r["value"] is not None]
        xx=[r["target"] for r in points];yy=[r["value"] for r in points]
        b.plot(xx,yy,color=color,ls=ls,lw=1.4,marker="o" if field=="matched" else "s",ms=3,label=label)
        if field=="matched":
            for r in points:
                if r["paired_95"] is not None:b.vlines(r["target"],*r["paired_95"],lw=.9,color=color,alpha=.6)
    b.set(xlabel="Mean full-token ceiling",ylabel="Accuracy difference (pp)",xticks=[400,600,800])
    b.legend(frameon=False,fontsize=6.8,loc="upper left")
    save(fig,"frontiers")

    # Frozen deployments are separate from test-optimized mixture frontiers.
    recipes=[r for r in result["frozen"] if r["match"]=="tokens" and r.get("accuracy_delta_pp") and r["target"]<=800]
    fig,(a,b)=plt.subplots(1,2,figsize=(7.1,2.7));fig.subplots_adjust(wspace=.6,left=.1,bottom=.22,top=.85)
    for ax,key,title,label in ((a,"accuracy_delta_pp","a   Accuracy of frozen deployments","Accuracy difference (pp)"),
                               (b,"tokens_saved_pct","b   Full-token savings","Tokens saved (%)")):
        base(ax,title);ax.axvline(0,color=GREY,lw=.9,ls="--")
        for i,r in enumerate(recipes):
            d=r[key];lo,hi=d["paired_95"];value=d["value"]
            color=TEAL if r["target"]==600 else BLUE
            ax.errorbar(value,i,xerr=[[value-lo],[hi-value]],fmt="o",color=color,ms=5 if r["target"]==600 else 3.5,
                        lw=1.2 if r["target"]==600 else .85,capsize=2)
        ax.set(yticks=range(len(recipes)),yticklabels=[str(r["target"]) for r in recipes],xlabel=label,ylabel="Validation token target")
        ax.invert_yaxis();ax.grid(False)
    save(fig,"matched")

    fig,(a,b)=plt.subplots(1,2,figsize=(7.1,2.7),gridspec_kw={"width_ratios":[1,1]})
    fig.subplots_adjust(wspace=.48,left=.13,bottom=.22,top=.84)
    base(a,"a   First-checkpoint allocation")
    for y,key in enumerate(("old","voc")):
        info=result["first_step"][key];stop=info["discretionary_stop"]["n"];cont=info["continued"]["n"]
        a.barh(y,stop,color=ORANGE,height=.42,label="Stop" if y==0 else None)
        a.barh(y,cont,left=stop,color=TEAL,height=.42,label="Continue" if y==0 else None)
        if stop>50:
            a.text(stop/2,y,str(stop),ha="center",va="center",size=7.4,color="white")
        else:
            a.annotate(str(stop),(stop/2,y-.21),xytext=(stop/2+12,y-.36),
                       ha="center",size=7,color=ORANGE,
                       arrowprops=dict(arrowstyle="-",lw=.6,color=ORANGE))
        a.text(stop+cont/2,y,str(cont),ha="center",va="center",size=7.4,color="white")
    a.set(yticks=[0,1],yticklabels=["Previous VoC","Paired VoC"],xlabel="Questions",xlim=(0,512),ylim=(-.65,1.65))
    a.invert_yaxis();a.legend(frameon=False,ncol=2,fontsize=7,loc="upper right");a.grid(False)
    base(b,"b   Rescue prediction is the bottleneck")
    p=result["first_step_predictions"]
    x=np.arange(2)
    b.bar(x-.17,[100*p[k]["predicted_mean"] for k in ("rescue","spoil")],.32,color=BLUE,label="Predicted mean")
    b.bar(x+.17,[100*p[k]["realized_rate"] for k in ("rescue","spoil")],.32,color=TEAL,label="Observed rate")
    for i,k in enumerate(("rescue","spoil")):
        b.text(i,100*max(p[k]["predicted_mean"],p[k]["realized_rate"])+1.1,f'AUC {p[k]["auc"]:.3f}',ha="center",size=7.6)
    b.set(xticks=x,xticklabels=["Rescue","Spoil"],ylabel="Probability (%)",ylim=(0,18.5))
    b.legend(frameon=False,fontsize=6.6,loc="upper right")
    save(fig,"first-checkpoint")
    architecture()
    metadata=dict(source_files={f:digest(SOURCE/f) for f in ("RESULTS.json","measurements.csv","all-baselines.csv")},
                  study_questions=512,new_gpu_results=False,
                  notes="Restyled existing audited evidence; no synthetic data, smoothing, or invented external-method results.")
    (OUT/"provenance.json").write_text(json.dumps(metadata,indent=2)+"\n")


if __name__=="__main__":draw()
