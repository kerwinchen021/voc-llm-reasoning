"""Empirical token–accuracy frontiers, matched differences and token forecast errors."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

from scripts.plot_comparison import fixed_mixture_envelope, save_figure
from scripts.sequential_stopping import STUDY


INK="#243647"
MUTED="#526775"
TEAL="#097675"
RED="#a33545"
AMBER="#a96724"
STYLES={"fixed":("Fixed budget","#263e56","s"),"confidence":("Confidence","#6885a4","^"),
        "gain_only":("Gain only","#79708c","P"),"constant_cost":("Nominal token cost",AMBER,"D"),
        "predicted_cost":("Predicted token cost",TEAL,"o")}


def decorate(axis):
    axis.spines[["top","right"]].set_visible(False)
    axis.spines[["bottom","left"]].set_color("#9bb1ba")
    axis.grid(axis="y",color="#dde7e9",linewidth=.7)
    axis.tick_params(colors=MUTED)
    axis.set_axisbelow(True)


def frontier(points, axis, color, style="-"):
    xx,yy=np.asarray(points,dtype=float).T
    x=np.unique(np.r_[np.linspace(min(xx),max(xx),240),xx])
    y=fixed_mixture_envelope(xx[:,None],yy[:,None],x)
    axis.plot(x,y,ls=style,c=color,lw=2.3,zorder=3)


def draw():
    with (STUDY/"measurements.csv").open() as f:
        rows=list(csv.DictReader(f))
    result=json.loads((STUDY/"RESULTS.json").read_text())
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"text.color":INK,"axes.labelcolor":INK,
                         "axes.titlecolor":INK,"svg.fonttype":"none"})
    n=result["distinct_questions"]
    fig,(a,b)=plt.subplots(1,2,figsize=(13.3,5.8),gridspec_kw={"width_ratios":[1.38,1]})
    fig.subplots_adjust(left=.079,right=.98,bottom=.25,top=.76,wspace=.28)
    fig.text(.076,.951,"What does another reasoning step buy?",size=19,weight="bold")
    fig.text(.077,.887,f"{n} new GSM8K questions  ·  Qwen3-0.6B  ·  eager decoding for all methods  ·  one shared path per question",color=MUTED,size=10)
    a.set_title("A   Complete operating grid",loc="left",weight="semibold",pad=12)
    all_points={}
    for family,(label,color,marker) in STYLES.items():
        points=sorted({(float(r["tokens"]),float(r["accuracy"])) for r in rows if r["family"]==family})
        all_points[family]=points
        x,y=np.asarray(points).T
        a.scatter(x,y,c=color,s=25 if family!="predicted_cost" else 30,marker=marker,
                  alpha=.84 if family in ("fixed","predicted_cost") else .58,lw=.45,edgecolors="white",zorder=4)
    frontier(all_points["predicted_cost"],a,TEAL)
    controls=all_points["fixed"]+all_points["confidence"]+all_points["gain_only"]
    frontier(controls,a,"#263e56","--")
    frontier(all_points["constant_cost"],a,AMBER,":")
    a.set(xlabel="Mean full generated tokens per question",ylabel="Accuracy")
    a.yaxis.set_major_formatter(PercentFormatter(1,decimals=0));decorate(a)
    b.set_title("B   Fixed cap vs replanning at λ = 0.04",loc="left",weight="semibold",pad=12)
    for family,style in (("fixed","--"),("predicted_cost","-"),("constant_cost",":")):
        subset=sorted((r for r in rows if r["family"]==family and
                       (family=="fixed" or float(r["parameter"])==.04)),key=lambda r:int(r["cap"]))
        x=[int(r["cap"]) for r in subset];y=[float(r["accuracy"]) for r in subset]
        label,color,marker=STYLES[family]
        b.plot(x,y,ls=style,color=color,lw=2,marker=marker,ms=4.7,label=label)
    b.set(xlabel="Maximum reasoning allowance (tokens)",ylabel="Accuracy",xticks=[128,256,384,512,640,768])
    b.yaxis.set_major_formatter(PercentFormatter(1,decimals=0));decorate(b)
    ymin=min(y for points in all_points.values() for _,y in points)
    ymax=max(y for points in all_points.values() for _,y in points)
    for ax in (a,b):
        ax.set_ylim(ymin-.014,ymax+.014)
    handles=[Line2D([],[],marker=m,ls="",color=c,label=label,ms=6) for label,c,m in STYLES.values()]
    fig.legend(handles=handles,loc="lower left",bbox_to_anchor=(.071,.093),ncol=5,frameon=False,fontsize=8.8)
    fig.text(.077,.063,"A: each marker is a distinct measured point. Lines trace attainable averages from input-independent mixtures of rules.",size=8,color=MUTED)
    fig.text(.077,.027,"B: all six caps include the first reasoning chunk. Full tokens also include the entire final answer, with a 4,096-token allowance.",size=8,color=MUTED)
    save_figure(fig,STUDY/"01-token-accuracy");plt.close(fig)

    fig,(a,b)=plt.subplots(1,2,figsize=(12.6,5.4))
    fig.subplots_adjust(left=.087,right=.975,bottom=.22,top=.74,wspace=.32)
    fig.text(.083,.94,"Comparing the frontiers at the same resource or quality",size=17,weight="bold")
    fig.text(.085,.875,"Predicted-cost VoC vs the combined fixed, confidence and gain-only baseline frontier",size=10,color=MUTED)
    for axis,mode,title,xlabel,ylabel in [
        (a,"accuracy","A   Minimum tokens at a quality floor","Target accuracy","Tokens saved (%)"),
        (b,"tokens","B   Best accuracy under a token cap","Mean token ceiling","Accuracy gain (percentage points)")]:
        section=[r for r in result["matched"] if r["match"]==mode and not r["label"].startswith("Fixed")]
        x=np.asarray([r["target"] for r in section]);y=np.array([np.nan if r["value"] is None else r["value"] for r in section])
        axis.set_title(title,loc="left",weight="semibold",pad=12)
        axis.plot(x,y,color=TEAL,marker="o",ms=6,lw=1.8,zorder=3)
        for xi,yi,r in zip(x,y,section):
            if r["paired_95"] is not None:
                axis.vlines(xi,*r["paired_95"],color=TEAL,alpha=.55,lw=1.8)
            elif not np.isfinite(yi):
                axis.plot(xi,.03,marker="x",color=MUTED,transform=axis.get_xaxis_transform(),ms=6)
            else:
                axis.plot(xi,yi,marker="o",ms=6,mfc="white",mec=TEAL,zorder=4)
        axis.axhline(0,color="#536a77",ls="--",lw=1)
        axis.set(xlabel=xlabel,ylabel=ylabel,xticks=x)
        axis.yaxis.set_major_locator(MaxNLocator(6));decorate(axis)
        if mode=="accuracy":axis.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    fig.text(.085,.084,"Above zero favors VoC. Bars are pointwise 95% paired question-bootstrap intervals. Hollow circles have incomplete bootstrap support.",color=MUTED,size=8)
    fig.text(.085,.043,"Crosses mark targets outside observed support. The comparison uses the best attainable mixture in each family at each target.",color=MUTED,size=8)
    save_figure(fig,STUDY/"02-matched-comparisons");plt.close(fig)

    with (STUDY/"token-forecasts.csv").open() as f:
        records=[r for r in csv.DictReader(f) if int(r["planned_cap"])>int(r["checkpoint"])]
    p=np.array([float(r["predicted_increment"]) for r in records])
    actual=np.array([float(r["actual_increment"]) for r in records])
    fig,(a,b)=plt.subplots(1,2,figsize=(11.8,5.25),gridspec_kw={"width_ratios":[1.18,1]})
    fig.subplots_adjust(left=.089,right=.965,bottom=.205,top=.74,wspace=.31)
    fig.text(.087,.94,"Can the planner anticipate the extra tokens?",size=18,weight="bold")
    fig.text(.089,.875,"Held-out forecasts use only the question and current reasoning prefix. Costs include the final answer.",color=MUTED,size=10)
    a.set_title("A   Predicted vs realized incremental cost",loc="left",weight="semibold",pad=11)
    bins=np.array_split(np.argsort(p),min(10,len(p)))
    px=[p[t].mean() for t in bins];ay=[actual[t].mean() for t in bins]
    lim=[min(0,min(px),min(ay)),max(max(px),max(ay))*1.025]
    a.plot(lim,lim,ls="--",lw=1,c=MUTED,label="Perfect calibration")
    a.plot(px,ay,c=TEAL,lw=1.5,marker="o",ms=5,label="Forecast deciles")
    a.set(xlabel="Predicted additional tokens",ylabel="Observed additional tokens");decorate(a);a.legend(frameon=False)
    b.set_title("B   Mean absolute prediction error",loc="left",weight="semibold",pad=11)
    metrics=result["cost_forecasts"]["incremental"]
    vals=[metrics[k]["mae"] for k in ("nominal_increment","mean_increment","predicted_increment")]
    names=["Nominal chunk","Training mean","Prefix model"]
    bars=b.barh(range(3),vals,color=["#c6b099","#9cabb6",TEAL],height=.47)
    b.bar_label(bars,fmt="%.1f",padding=4,size=9);b.set_yticks(range(3),names);b.invert_yaxis()
    b.set_xlim(0,max(vals)*1.17);b.set_xlabel("Mean absolute error (tokens)");decorate(b)
    fig.text(.089,.065,"One forecast per eligible prefix and candidate later cap. Each dot averages one equally sized group of forecasts.",color=MUTED,size=8)
    save_figure(fig,STUDY/"03-token-cost-forecast");plt.close(fig)


if __name__=="__main__":
    draw()
