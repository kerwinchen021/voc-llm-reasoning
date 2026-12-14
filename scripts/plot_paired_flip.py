"""Publication figures from the validation-locked eager stopping experiment."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

from scripts.paired_flip_stopping import ANCHOR, STUDY, upper_hull, read
from scripts.plot_comparison import save_figure

RED="#a43348"
BLUE="#205b81"
LIGHT="#8ba9bf"
INK="#1c2c3b"
GREY="#596b78"
GRID="#dce6e9"
GREEN="#16746e"


def style(ax):
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#adbdc6")
    ax.tick_params(colors=GREY,labelsize=9)
    ax.grid(axis="y",linewidth=.7,color=GRID)
    ax.set_axisbelow(True)


def header(fig,title,sub):
    fig.text(.077,.954,title,color=INK,size=19,weight="bold",va="top")
    fig.text(.078,.88,sub,color=GREY,size=10,va="top")


def rows(name):
    with (STUDY/name).open() as f:
        return list(csv.DictReader(f))


def point(row):
    return (float(row["full_tokens"]),float(row["accuracy"]),row["policy"])


def curve(ax,points,color,line,end):
    h=upper_hull(points)
    x,y,_=zip(*h)
    ax.plot([*x,end],[*y,y[-1]],color=color,ls=line,lw=2.3,zorder=3)


def match_panel(ax,records,mode,stress):
    chosen=[r for r in records if r["match"]==mode]
    finite=[r for r in chosen if r["value"] is not None]
    color=RED
    for r in finite:
        x=r["target"]
        ci=r["paired_95"]
        if ci is not None:
            ax.vlines(x,*ci,color=color,lw=1.35,alpha=.72)
            ax.scatter([x],[r["value"]],s=34,color=color,zorder=4)
        else:
            ax.scatter([x],[r["value"]],s=34,color="white",edgecolors=color,linewidth=1.5,zorder=4)
    if finite:
        ax.plot([r["target"] for r in finite],[r["value"] for r in finite],color=color,lw=1.1,alpha=.8)
    for r in chosen:
        if r["value"] is None:
            ax.scatter(r["target"],.02,marker="x",s=25,color=GREY,transform=ax.get_xaxis_transform(),clip_on=False)
    ax.axhline(0,color=INK,ls="--",lw=1)
    strongest=[r for r in stress if r["match"]==mode and r["value"] is not None]
    ax.plot([r["target"] for r in strongest],[r["value"] for r in strongest],
            ls=":",lw=2,color=LIGHT,marker="s",ms=3,label="Full-grid comparator")
    ax.yaxis.set_major_locator(MaxNLocator(6))
    style(ax)
    span=max(r["target"] for r in chosen)-min(r["target"] for r in chosen)
    ax.set_xlim(min(r["target"] for r in chosen)-span*.05,max(r["target"] for r in chosen)+span*.05)
    if mode=="accuracy":
        ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=1))
        ax.set_xticks([.65,.70,.75,.80,.85])
        ax.set(xlabel="Accuracy floor on held-out questions",ylabel="Full tokens saved (%)")
    else:
        ax.set(xlabel="Mean full token ceiling",ylabel="Accuracy gain (percentage points)")


def draw():
    result=read(STUDY/"RESULTS.json")
    measurements=rows("measurements.csv");controls=rows("all-baselines.csv")
    n=result["test_n"]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.labelcolor":INK,
                         "text.color":INK,"svg.fonttype":"none","axes.titlecolor":INK})
    fig,(a,b)=plt.subplots(1,2,figsize=(13.4,5.75),gridspec_kw={"width_ratios":[1.55,1.]})
    fig.subplots_adjust(left=.078,right=.975,top=.755,bottom=.235,wspace=.30)
    header(fig,"Does continued reasoning earn its tokens?",
           f"{n} held-out GSM8K questions   ·   Qwen3-0.6B   ·   same prefix, eager solver and full-answer allowance")
    a.set_title("A   Accuracy at each measured token cost",loc="left",pad=13,weight="bold")
    just_v=[point(r) for r in measurements if r["voc"]=="True"]
    just_b=[point(r) for r in measurements if r["baseline"]=="True"]
    all_b=[point(r) for r in controls]
    end=max(x for x,_,_ in just_v+just_b+all_b)
    for group,marker,color,size in ((all_b,".",LIGHT,17),(just_b,"s",BLUE,40),(just_v,"o",RED,46)):
        pts=sorted({(x,y) for x,y,_ in group})
        x,y=zip(*pts)
        a.scatter(x,y,s=size,marker=marker,c=color,lw=.5,edgecolors="white",zorder=4)
    curve(a,just_v,RED,"-",end)
    curve(a,just_b,BLUE,"--",end)
    curve(a,all_b,LIGHT,":",end)
    a.set(xlabel="Mean generated tokens per question",ylabel="Answer accuracy")
    a.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    style(a)
    b.set_title("B   Accuracy gain at the same mean token budget",loc="left",weight="bold",pad=13)
    match_panel(b,result["matched"],"tokens",result["all_baseline_stress"])
    b.legend(handles=[Line2D([],[],color=c,ls=l,label=t) for c,l,t in
             ((RED,"-","Against validation selection"),(LIGHT,":","Against full grid"))],
             loc="upper left",frameon=False,fontsize=8)
    handles=[Line2D([],[],label=s,color=c,ls=l,marker=m,ms=5) for s,c,l,m in
             (("Paired-flip VoC",RED,"-","o"),("Validation-selected baselines",BLUE,"--","s"),
              ("Full baseline grid, exploratory",LIGHT,":","."))]
    fig.legend(handles=handles,bbox_to_anchor=(.068,.105),loc="lower left",ncol=3,frameon=False,fontsize=9)
    fig.text(.078,.06,"A   Points are measured policies. Lines use question-independent mixtures within each pool. Both sides lock their main menus on validation.",size=8.5,color=GREY)
    fig.text(.078,.025,"B   The zero line marks a tie. Bars show pointwise 95% paired question-bootstrap intervals. Open markers have incomplete bootstrap support.",size=8.5,color=GREY)
    save_figure(fig,STUDY/"01-token-frontiers");plt.close(fig)

    fig,(a,b)=plt.subplots(1,2,figsize=(12.5,5.55))
    fig.subplots_adjust(left=.081,right=.97,top=.755,bottom=.29,wspace=.32)
    header(fig,"Where do the two policies match?",
           "Thresholds fixed using 192 validation questions   ·   test targets constrain average generated tokens or aggregate accuracy")
    a.set_title("A   Tokens saved at the same accuracy floor",loc="left",pad=13,weight="bold")
    match_panel(a,result["matched"],"accuracy",result["all_baseline_stress"])
    a.legend(handles=[Line2D([],[],color=c,ls=l,label=t) for c,l,t in
             ((RED,"-","Against validation selection"),(LIGHT,":","Against full grid"))],
             loc="upper right",frameon=False,fontsize=8)
    b.set_title("B   Did the frozen 600-token recipes transfer?",loc="left",pad=13,weight="bold")
    recipe=next(r for r in result["frozen"] if r["match"]=="tokens" and r["target"]==600)
    old=read(STUDY/"validation-lock.json")["validation_metrics"]
    for fam,color in (("voc",RED),("baseline",BLUE)):
        mix=recipe[fam+"_recipe"]
        if not mix:
            continue
        vt=sum(w*old[p]["tokens"] for p,w in mix)
        va=sum(w*old[p]["accuracy"] for p,w in mix)
        tt,ta=recipe[fam+"_tokens"],recipe[fam+"_accuracy"]
        b.plot([vt,tt],[va,ta],ls="--",alpha=.7,color=color)
        b.scatter(vt,va,s=64,marker="s",color="white",edgecolors=color,linewidth=1.4,zorder=3)
        b.scatter(tt,ta,s=60,marker="o",color=color,zorder=4)
    b.axvline(600,color=GREY,ls=":",lw=1)
    b.set(xlabel="Mean generated tokens per question",ylabel="Accuracy")
    b.yaxis.set_major_formatter(PercentFormatter(1,decimals=1))
    style(b)
    custom=[Line2D([],[],color=c,lw=2,label=s) for c,s in ((RED,"Paired-flip VoC"),(BLUE,"Baseline"))]
    custom.extend(Line2D([],[],ls="",color=GREY,marker=m,mfc=fc,label=s) for m,fc,s in
                  (("s","white","Validation"),("o",GREY,"New questions")))
    fig.legend(handles=custom,bbox_to_anchor=(.072,.115),loc="lower left",ncol=4,frameon=False)
    fig.text(.082,.078,"A   Open circles have incomplete bootstrap support. Crosses mark infeasible targets for validation-selected menus.",size=8.3,color=GREY)
    fig.text(.082,.043,"B   Both mixture weights are fixed before evaluation. Differences in actual cost and accuracy on new questions remain visible.",size=8.3,color=GREY)
    save_figure(fig,STUDY/"02-matched-quality");plt.close(fig)

    fig,(a,b)=plt.subplots(1,2,figsize=(12.4,5.6),gridspec_kw={"width_ratios":[.9,1.25]})
    fig.subplots_adjust(left=.084,right=.97,top=.75,bottom=.24,wspace=.31)
    header(fig,"Who gets another reasoning step?","Same 512 questions at the first 128 reasoning tokens   ·   cap-384 diagnostic locked on validation")
    a.set_title("A   First-checkpoint decisions",loc="left",weight="bold",pad=12)
    s=result["first_step"];labels=["Previous VoC","Paired-flip VoC"]
    offsets=np.zeros(2)
    for category,label,color in (("continued","Continue",GREEN),("discretionary_stop","Stop","#be8d6f"),("forced","Natural end / EOS","#c2c9cd")):
        y=np.asarray([s[k][category]["n"] for k in ("old","voc")])
        a.barh([1,0],y,left=offsets,color=color,height=.48,label=label)
        for yi,off,count in zip([1,0],offsets,y):
            if count>=24:a.text(off+count/2,yi,str(count),ha="center",va="center",fontsize=11,weight="bold",color="white")
        offsets+=y
    a.set(yticks=[1,0],yticklabels=labels,xlabel="Questions",xlim=(0,n),ylim=(-.68,1.68))
    style(a)
    b.set_title("B   Corrections and regressions among continuations",loc="left",weight="bold",pad=12)
    for j,(name,label,color) in enumerate((("rescue","Wrong → correct",GREEN),("spoil","Correct → wrong",RED))):
        y=[s[k]["continued"]["deployed_transitions"][name] for k in ("old","voc")]
        b.bar(np.arange(2)+(.18 if j else -.18),y,width=.33,color=color,label=label)
        for i,h in enumerate(y):
            b.annotate(str(h),(i+(.18 if j else -.18),h),xytext=(0,4),textcoords="offset points",ha="center")
    b.set(xticks=[0,1],xticklabels=labels,ylabel="Questions changing correctness")
    b.margins(y=.21)
    style(b)
    a.legend(loc="upper left",bbox_to_anchor=(-.02,-.20),ncol=3,frameon=False,fontsize=8)
    b.legend(loc="upper left",bbox_to_anchor=(0,-.20),ncol=2,frameon=False,fontsize=8)
    fig.text(.085,.06,"Each flip compares the same prefix's immediate answer with the answer actually chosen by that policy. Counts include each question once.",size=8.3,color=GREY)
    fig.text(.085,.025,"Policies can continue different numbers of questions. Separate both-unchanged outcomes and fixed-384 counterfactuals appear in first-checkpoint.csv.",size=8.3,color=GREY)
    save_figure(fig,STUDY/"03-first-checkpoint");plt.close(fig)


if __name__=="__main__":
    draw()
