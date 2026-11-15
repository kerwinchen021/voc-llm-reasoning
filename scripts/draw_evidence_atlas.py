"""Render audited evidence as editable matrices, maps and paired comparisons.

This renderer only reads completed result archives. It neither fits policies nor
selects operating points. Line segments denote intervals or paired differences,
never an interpolated trend across discrete configurations.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, LINE = "#203347", "#647588", "#CBD7E0"
TEAL, BLUE, AMBER, CORAL = "#16857E", "#446C96", "#C48A42", "#C86670"
PALE, GRAY = "#F4F7FA", "#DCE4EC"
COLORS = [TEAL, BLUE, AMBER]
AUDIT = []
INPUTS = {}
RECORDS = {}


def read(path):
    p = ROOT / path
    INPUTS[path] = hashlib.sha256(p.read_bytes()).hexdigest()
    return json.loads(p.read_text())


def rows(path):
    p = ROOT / path
    INPUTS[path] = hashlib.sha256(p.read_bytes()).hexdigest()
    with p.open() as f:
        return list(csv.DictReader(f))


def setup():
    family = "Arial"
    try:
        font_manager.findfont(font_manager.FontProperties(family=family), fallback_to_default=False)
    except ValueError:
        family = "DejaVu Sans"
    plt.rcParams.update({"font.family": family, "font.size": 7.6,
        "axes.labelsize": 7.5, "axes.titlesize": 8.4, "text.color": INK,
        "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
        "axes.edgecolor": LINE, "axes.linewidth": .6, "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "svg.hashsalt": "audited-evidence-atlas",
        "mathtext.fontset": "dejavusans", "axes.unicode_minus": False})


def canvas(title, subtitle, height=3.0):
    fig = plt.figure(figsize=(6.75, height), facecolor="white")
    fig.text(.018, .955, title, size=11.3, weight="bold", va="top")
    fig.text(.018, .867, subtitle, size=7.3, color=MUTED, va="top")
    return fig


def text(fig, x, y, s, size=7.5, color=INK, **kw):
    return fig.text(x, y, s, fontsize=size, color=color, **kw)


def panel(ax, label):
    ax.set_title(label, loc="left", weight="bold", pad=11)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=2.5, width=.6, labelsize=7.2)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#E9EEF3", lw=.55)
    ax.set_axisbelow(True)


def stripe(ax, n):
    for i in range(n):
        if i % 2 == 0:
            ax.axhspan(i-.43, i+.43, color=PALE, lw=0, zorder=0)


def interval(ax, y, value, ci, color=TEAL, marker="o", size=4.7):
    lo, hi = map(float, ci)
    assert np.isfinite([lo, hi, value]).all() and lo <= hi
    ax.plot([lo, hi], [y, y], color=color, lw=1.35, solid_capstyle="round", zorder=3)
    ax.plot([lo, hi], [y, y], "|", color=color, ms=4, mew=.8, zorder=3)
    ax.plot(value, y, marker, color=color, ms=size, mec="white", mew=.55, zorder=4)


def note(fig, content):
    fig.text(.018, .018, content, fontsize=7.1, color=MUTED, va="bottom", linespacing=1.22)


def box(fig, x, y, w, h, fc=PALE, ec="none", radius=.012):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                      transform=fig.transFigure, fc=fc, ec=ec, lw=.65, zorder=0)
    fig.add_artist(p)
    return p


def save(fig, out, name, record):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    outside = []
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        b = t.get_window_extent(renderer)
        fb = fig.bbox
        if b.x0 < -1 or b.y0 < -1 or b.x1 > fb.x1+1 or b.y1 > fb.y1+1:
            outside.append(t.get_text())
    AUDIT.append(dict(figure=name, inches=list(fig.get_size_inches()),
                      text_outside_canvas=outside))
    RECORDS[name] = record
    for ext in ("pdf", "svg", "png"):
        path=out / f"{name}.{ext}"
        fig.savefig(path, dpi=320, facecolor="white")
        if ext=="svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines())+"\n")
    plt.close(fig)


def primary(metrics, out):
    keys = ["voc", "internal_baseline", "deer"]
    labels = ["VoC", "Internal control", "DEER"]
    fig = canvas("Similar answer quality, different output costs",
                 "Repeated pilot  /  96 questions × 2 repeats  /  policies frozen on validation", 2.9)
    a = fig.add_axes([.21, .25, .32, .48])
    b = fig.add_axes([.64, .25, .33, .48])
    for ax, title in [(a, "a   Answer accuracy"), (b, "b   Complete output cost")]:
        panel(ax, title); stripe(ax, 3)
        ax.set(ylim=(2.55, -.55), yticks=range(3))
    a.set_yticklabels(labels, fontweight="bold"); b.set_yticklabels([])
    a.set(xlim=(65, 89), xticks=[65, 75, 85], xlabel="Correct answers (%)")
    b.set(xlim=(0, 740), xticks=[0, 200, 400, 600], xlabel="Generated tokens / question")
    for i, (k, c) in enumerate(zip(keys, COLORS)):
        r = metrics[k]
        interval(a, i, 100*float(r["accuracy"]), [100*float(r[x]) for x in ["accuracy_low", "accuracy_high"]], c)
        b.barh(i, float(r["full_tokens"]), height=.34, color=c, alpha=.13, zorder=1)
        interval(b, i, float(r["full_tokens"]), [float(r[x]) for x in ["tokens_low", "tokens_high"]], c)
        for ax, value, label in [(a, 100*float(r["accuracy"]), f"{100*float(r['accuracy']):.2f}%"),
                                 (b, float(r["full_tokens"]), f"{float(r['full_tokens']):.1f}")]:
            ax.annotate(label, (value, i), xytext=(0, 10), textcoords="offset points",
                        ha="center", color=c, weight="bold", size=8)
    note(fig, "Whiskers: 95% question-clustered intervals. DEER includes discarded provisional answers.\nUse paired contrasts to assess differences; marginal intervals alone do not establish superiority.")
    save(fig, out, "01-frozen-primary", {k: metrics[k] for k in keys})


def contrasts(result, audit, out):
    data = [("VoC vs internal", audit["primary_vs_baseline"], TEAL),
            ("VoC vs DEER", result["voc_vs_deer"]["difference"], TEAL),
            ("Internal vs DEER", result["internal_baseline_vs_deer"]["difference"], BLUE)]
    fig = canvas("Cost savings need a paired quality check",
                 "Repeated pilot  /  first method minus comparator  /  positive favors the first method", 2.95)
    for j, (pos, title, limits, ticks, label) in enumerate([
        ([.235,.25,.30,.48], "a   Accuracy change", (-5.5,8), [-4,0,4,8], "Percentage points"),
        ([.655,.25,.31,.48], "b   Tokens saved", (-110,110), [-100,0,100], "Full tokens / question")]):
        ax=fig.add_axes(pos); panel(ax,title); stripe(ax,3)
        ax.axvline(0,color=INK,lw=.85,zorder=2)
        for i, (_, r, c) in enumerate(data):
            scale=100 if j==0 else -1
            ci=sorted(v*scale for v in r["ci95"][j]); v=r["mean"][j]*scale
            interval(ax,i,v,ci,c)
            ax.annotate(f"{v:+.2f}" if j==0 else f"{v:+.1f}",(v,i),xytext=(0,10),
                        textcoords="offset points",ha="center",weight="bold",color=c,size=7.6,
                        bbox=dict(facecolor="white",edgecolor="none",pad=.45,alpha=.95))
        ax.set(xlim=limits,xticks=ticks,ylim=(2.55,-.55),yticks=range(3),xlabel=label)
        ax.set_yticklabels([x[0] for x in data] if j==0 else [])
    note(fig, "95% question-bootstrap intervals retain both repetitions of each question.\nAgainst DEER, both intervals include zero: this pilot does not establish an efficiency advantage.")
    save(fig,out,"02-paired-differences",data)


def budgets(result,audit,out):
    internal={r["target"]:r["means"] for r in audit["frozen_token_recipes"]}
    data=[dict(target=r["validation_token_target"],means={**internal[r["validation_token_target"]],**r["means"]}) for r in result["frozen_budgets"]]
    fig=canvas("A larger target can select the same recipe",
               "Repeated pilot  /  evaluation outcomes of validation-frozen budget recipes",3.15)
    ax=fig.add_axes([.20,.26,.77,.43]);ax.set(xlim=(-.5,5.5),ylim=(2.5,-.5));ax.axis("off")
    cmap=LinearSegmentedColormap.from_list("under_target",["#E3F0ED","#54A79A"])
    for i,(key,label,c) in enumerate(zip(["voc","baseline","deer"],["VoC","Internal control","DEER"],COLORS)):
        ax.text(-.65,i,label,ha="right",va="center",color=c,weight="bold",size=7.6)
        for j,r in enumerate(data):
            v=r["means"].get(key)
            fill="#F1F3F6" if v is None else ("#FAE8DB" if v[1]>r["target"] else cmap(min(1,(r["target"]-v[1])/300)))
            ax.add_patch(FancyBboxPatch((j-.455,i-.43),.91,.86,boxstyle="round,pad=0,rounding_size=.08",fc=fill,ec="white",lw=.8))
            if v is None:
                ax.text(j,i,"Unavailable",ha="center",va="center",color=MUTED,size=7.1)
            else:
                ax.text(j,i-.11,f"{v[1]:.1f}",ha="center",va="center",size=9.2,weight="bold")
                ax.text(j,i+.20,f"{100*v[0]:.2f}%",ha="center",va="center",size=7.4)
    for j,r in enumerate(data):
        ax.text(j,-.74,str(r["target"]),ha="center",weight="bold",size=8,clip_on=False)
    text(fig,.20,.785,"VALIDATION TOKEN TARGET",7.1,color=MUTED)
    box(fig,.20,.125,.77,.09,"#EEF5F3")
    text(fig,.215,.164,"600, 700 and 800 repeat the same recipe within each method.",7.6,va="center")
    note(fig,"Each cell: realized full tokens (bold) and answer accuracy. Green: below target; amber: above.\nGray: no feasible validation recipe. These are discrete settings, not a continuous scaling curve.")
    save(fig,out,"03-budget-transfer",data)


def diagnostics(audit,cv,control,out):
    fig=canvas("Repeated labels do not yet yield a better predictor",
               "Repeated pilot  /  model selection uses training questions only  /  lower error is better",3.1)
    a=fig.add_axes([.16,.32,.34,.31]);a.axis("off");a.set(xlim=(-.5,2.5),ylim=(1.5,-.5))
    text(fig,.018,.76,"a",9,weight="bold");text(fig,.16,.76,"Training-fold gain MSE",8.5,weight="bold")
    cmap=LinearSegmentedColormap.from_list("mse",["#D6EDE6","#F3F6F9","#E8DFE9"])
    norm=Normalize(.064,.092)
    for i,mode in enumerate(["numeric","semantic"]):
        a.text(-.65,i,mode.title(),ha="right",va="center",size=7.5)
        for j,alpha in enumerate([1,10,100]):
            r=next(x for x in cv if x["mode"]==mode and x["alpha"]==alpha)
            a.add_patch(FancyBboxPatch((j-.46,i-.41),.92,.82,boxstyle="round,pad=0,rounding_size=.07",fc=cmap(norm(r["net_gain_mse"])),ec=TEAL if (mode,alpha)==("numeric",100) else "white",lw=1.1))
            a.text(j,i,f"{r['net_gain_mse']:.4f}",ha="center",va="center",size=8.5,weight="bold" if (mode,alpha)==("numeric",100) else "normal")
    for j,v in enumerate([1,10,100]):a.text(j,-.72,f"α = {v}",ha="center",size=7.5,clip_on=False)
    baseline=control["controls"]["fold_mean_gain"]["gain_mse"]
    box(fig,.16,.175,.34,.10,"#F1F3F7")
    text(fig,.175,.225,f"Fold-mean control   {baseline:.4f}",7.7,va="center")
    b=fig.add_axes([.70,.30,.27,.41]);panel(b,"b   Held-out gain MSE")
    keys=["numeric","semantic","single_repeat"]
    for i,(key,c) in enumerate(zip(keys,[BLUE,TEAL,AMBER])):
        val=audit["heldout_prediction"][key]["net_gain_mse"]
        b.barh(i,val,height=.45,color=c,alpha=.20)
        b.plot(val,i,"o",color=c,ms=4.8)
        b.text(val+.004,i,f"{val:.4f}",va="center",size=7.5,weight="bold",color=c)
    b.set(xlim=(0,.105),xticks=[0,.04,.08],ylim=(2.55,-.55),yticks=range(3),yticklabels=["Numeric","Semantic","Single repeat"],xlabel="Mean squared error")
    note(fig,"Outlined cell: originally selected family and regularization. Fold-mean control was added post hoc.\nSingle-repeat retains the selected family and regularization; these held-out differences are descriptive.")
    save(fig,out,"04-controller-diagnostics",dict(cv=cv,fold_mean=baseline,heldout=audit["heldout_prediction"]))


def screen(r,out):
    assert r["status"]=="audited" and not r["fixture_only"] and r["validation_answers_first_read_after_audit"]
    v=r["validation"]; n=r["counts"]["validation"]
    delta=np.asarray(v["selected"]["question_accuracy"])-np.asarray(v["fixed384"]["question_accuracy"])
    assert n==128 and np.array_equal(v["selected"]["choices"],v["constant"]["choices"])
    assert all(x==0 for x in v["selected"]["choices"])
    fig=canvas("The learned policy collapses to the constant policy",
               "Prospective development  /  512 training + 128 validation questions  /  2 validation repeats",3.7)
    box(fig,.018,.675,.95,.105,"#F0F4F8")
    text(fig,.04,.73,"Learned policy  =  constant policy",8.5,weight="bold",va="center")
    fig.add_artist(FancyArrowPatch((.49,.73),(.57,.73),transform=fig.transFigure,arrowstyle="-|>",mutation_scale=9,color=MUTED,lw=.8))
    text(fig,.60,.73,"STOP on all 128 questions",9,weight="bold",color=CORAL,va="center")
    text(fig,.018,.62,"a   Where quality changes",8.5,weight="bold")
    ax=fig.add_axes([.018,.285,.43,.29]);ax.set(xlim=(-.5,15.5),ylim=(7.5,-.5));ax.axis("off")
    palette={-1:CORAL,-.5:"#E4A3AA",0:"#E2E8EF",.5:"#91C7BC",1:TEAL}
    counts={}
    for i,d in enumerate(delta):
        assert float(d) in palette
        counts[str(float(d))]=counts.get(str(float(d)),0)+1
        ax.add_patch(FancyBboxPatch((i%16-.42,i//16-.41),.84,.82,boxstyle="round,pad=0,rounding_size=.12",fc=palette[float(d)],ec="white",lw=.2))
    for x,label,c in [(.02,"Lower",CORAL),(.16,"Equal",GRAY),(.29,"Higher",TEAL)]:
        box(fig,x,.225,.015,.023,c,radius=.003);text(fig,x+.023,.236,label,7.2,va="center")
    text(fig,.018,.175,"One square = one validation question.",7.2,color=MUTED)
    text(fig,.018,.14,"Mean correctness relative to Fixed384.",7.2,color=MUTED)
    text(fig,.51,.62,"b   The registered screen fails",8.5,weight="bold")
    cv=100*r["cv"]["cv_relative_gain_mse_improvement"]
    val=100*(1-v["selected"]["gain_mse"]/v["constant"]["gain_mse"])
    box(fig,.51,.443,.46,.12,"#FBF1EF")
    text(fig,.526,.53,"Prediction gain vs constant",7.7,weight="bold")
    text(fig,.526,.478,f"CV {cv:+.2f}%   /   validation {val:+.2f}%",8.3,color=CORAL,weight="bold")
    text(fig,.526,.407,"Required: at least 5% reduction in both splits.",7.1,color=MUTED)
    for y,key,scale,label,unit,c in [(.335,"accuracy_difference",100,"Accuracy vs Fixed384","pp",CORAL),(.215,"tokens_saved",1,"Tokens saved vs Fixed384","",TEAL)]:
        q=r["comparisons"]["fixed384"][key];mean=q["mean"]*scale;lo,hi=np.asarray(q["ci95"])*scale
        text(fig,.526,y,label,7.5,weight="bold")
        number=f"{mean:+.3f}" if unit=="pp" else f"{mean:+.2f}"
        text(fig,.96,y,f"{number} {unit}".strip(),10,weight="bold",color=c,ha="right")
        text(fig,.526,y-.044,f"95% CI [{lo:.2f}, {hi:.2f}] {unit}".strip(),7.2,color=MUTED)
    note(fig,"Quality change is below the allowed -1 pp point loss. Utility does not improve against the constant policy.\nIntervals: paired question-bootstrap 95%. Tile saturation encodes |difference| = 0.5 or 1; no new results.")
    save(fig,out,"signal-scale-screen",dict(question_accuracy_difference=delta.tolist(),counts=counts,
        cv_gain_reduction_pct=cv,validation_gain_reduction_pct=val,comparisons=r["comparisons"],gate=r["development_gate"]))


def noise(raw,out):
    r=raw["reports"];keys=["numeric","semantic","single_repeat"]
    n=r["numeric"]["estimated_sampling_noise"]
    vals=[r["numeric"]["reference_noise_corrected_mse"]]+[r[k]["noise_corrected_mse"] for k in keys]
    obs=[r["numeric"]["reference_observed_mse"]]+[r[k]["observed_mse"] for k in keys]
    fig=canvas("Repeat noise dominates the observed prediction error",
               "Post-hoc diagnostic  /  96 exposed pilot questions  /  constant fitted on training only",3.05)
    a=fig.add_axes([.165,.29,.34,.43]);panel(a,"a   Decomposing the error")
    for i,(v,o,c) in enumerate(zip(vals,obs,[BLUE,BLUE,TEAL,AMBER])):
        a.barh(i,n,height=.51,color=GRAY);a.barh(i,v,left=n,height=.51,color=c)
        a.text(o+.001,i,f"{o:.4f}",va="center",size=7.3)
    a.set(yticks=range(4),yticklabels=["Constant","Numeric","Semantic","Single repeat"],ylim=(3.55,-.55),xlim=(0,.108),xticks=[0,.04,.08],xlabel="Mean squared error")
    b=fig.add_axes([.70,.29,.27,.43]);panel(b,"b   Difference vs constant");b.axvline(0,color=INK,lw=.8)
    for i,(key,c) in enumerate(zip(keys,[BLUE,TEAL,AMBER])):
        q=r[key];interval(b,i,q["paired_mse_difference"],q["paired_difference_question_bootstrap_ci95"],c)
    b.set(yticks=range(3),yticklabels=["Numeric","Semantic","Single repeat"],ylim=(2.55,-.55),xlim=(-.011,.013),xticks=[-.01,0,.01],xlabel="Paired MSE difference")
    box(fig,.165,.15,.014,.028,GRAY,radius=.002);text(fig,.188,.164,"Estimated repeat noise",7.1,va="center")
    box(fig,.51,.15,.014,.028,TEAL,radius=.002);text(fig,.533,.164,"Noise-corrected estimate",7.1,va="center")
    note(fig,"Colored residuals are estimates, not a claim of irreducible error; negative estimates would remain unclipped.\nNegative paired differences favor learning. All 95% intervals include zero.")
    save(fig,out,"noise-and-paired-risk",raw)


def matched(r,out):
    data=[x for x in r["frozen"] if x["match"]=="tokens" and x.get("accuracy_delta_pp") and x["target"]<=800]
    fig=canvas("Frozen recipes expose the quality-cost tradeoff",
               "Earlier sequential study  /  512 questions  /  independent of the repeated pilot",3.55)
    for j,(pos,key,title,lim,ticks) in enumerate([
        ([.15,.28,.34,.46],"accuracy_delta_pp","a   Accuracy change (pp)",(-3.2,3.2),[-3,0,3]),
        ([.64,.28,.33,.46],"tokens_saved_pct","b   Full-token savings (%)",(-5.7,6.6),[-5,0,5])]):
        ax=fig.add_axes(pos);panel(ax,title);stripe(ax,len(data));ax.axvline(0,color=INK,lw=.75)
        for i,d in enumerate(data):
            q=d[key];c=TEAL if d["target"]==600 else BLUE
            interval(ax,i,q["value"],q["paired_95"],c,size=5 if d["target"]==600 else 3.7)
        ax.set(xlim=lim,xticks=ticks,ylim=(len(data)-.4,-.7),yticks=range(len(data)),yticklabels=[str(x["target"]) for x in data] if j==0 else [])
        if j==0:ax.set_ylabel("Validation token target")
    box(fig,.15,.125,.82,.071,"#EAF4F1")
    special=next(x for x in data if x["target"]==600)
    text(fig,.17,.16,f"600-token target: {special['tokens_saved_pct']['value']:.2f}% fewer full tokens; quality interval still crosses zero.",7.5,va="center")
    note(fig,"Both panels compare to the frozen baseline recipe; whiskers are 95% question-bootstrap intervals.\nEvaluation cost can drift from the validation target. Teal highlights the 600-token validation recipe.")
    save(fig,out,"matched",data)


def frontiers(r,selected,all_b,out):
    fig=canvas("The strongest reference changes the apparent advantage",
               "Earlier sequential study  /  measured points and descriptive test-selected comparisons",3.45)
    a=fig.add_axes([.10,.26,.40,.48]);panel(a,"a   Measured operating points");a.grid(axis="y",color="#E9EEF3",lw=.55)
    a.scatter([float(x["full_tokens"]) for x in all_b],[100*float(x["accuracy"]) for x in all_b],s=8,color="#BDC8D3",marker=".",alpha=.65,label="Full grid (post hoc)")
    for key,c,m,label in [("baseline",BLUE,"s","Selected baselines"),("voc",TEAL,"o","Paired VoC")]:
        data=[x for x in selected if x[key]=="True"]
        a.scatter([float(x["full_tokens"]) for x in data],[100*float(x["accuracy"]) for x in data],s=19,c=c,marker=m,edgecolors="white",linewidths=.4,label=label,zorder=3)
    a.set(xlim=(350,880),ylim=(69,82),xticks=[400,600,800],yticks=[70,75,80],xlabel="Full generated tokens / question",ylabel="Accuracy (%)")
    a.legend(loc="lower right",frameon=False,fontsize=7.0,handletextpad=.3,labelspacing=.55)
    b=fig.add_axes([.68,.26,.29,.48]);panel(b,"b   Equal-token comparison");b.axvline(0,color=INK,lw=.8)
    matched=[x for x in r["matched"] if x["match"]=="tokens" and x["value"] is not None]
    full={x["target"]:x for x in r["all_baseline_stress"] if x["match"]=="tokens" and x["value"] is not None}
    for i,d in enumerate(matched):
        if d["paired_95"] is not None:
            interval(b,i-.13,d["value"],d["paired_95"],TEAL,size=3.7)
        else:
            b.plot(d["value"],i-.13,"o",color=TEAL,ms=3.7)
        if d["target"] in full:b.plot(full[d["target"]]["value"],i+.17,"s",color=MUTED,ms=3.7)
    b.set(ylim=(len(matched)-.4,-.7),xlim=(-1.7,4.2),xticks=[-1,0,2,4],yticks=range(len(matched)),yticklabels=[str(d["target"]) for d in matched],xlabel="Accuracy gain (pp)",ylabel="Token ceiling")
    text(fig,.68,.12,"Teal: selected; square: full grid.",7.1,color=MUTED)
    note(fig,"Right: expected mixture comparisons optimized on exposed evaluation data; descriptive, not deployable claims.\nTeal whiskers: reported paired 95% intervals. Full-grid squares are point estimates only.")
    save(fig,out,"frontiers",dict(selected=selected,full_grid=all_b,matched=matched,stress=full))


def checkpoint(r,out):
    fig=canvas("More continuation repairs errors, but also introduces them",
               "Earlier sequential study  /  first-checkpoint diagnostics on 512 questions",3.6)
    text(fig,.018,.77,"a   How computation is allocated",8.5,weight="bold")
    a=fig.add_axes([.19,.44,.33,.27]);a.axis("off");a.set(xlim=(0,512),ylim=(1.7,-.7))
    for i,(key,label) in enumerate([("old","Previous VoC"),("voc","Paired VoC")]):
        d=r["first_step"][key];stop=d["discretionary_stop"]["n"];cont=d["continued"]["n"]
        assert stop+cont==512
        a.barh(i,stop,color=AMBER,height=.47);a.barh(i,cont,left=stop,color=TEAL,height=.47)
        a.text(-12,i,label,ha="right",va="center",size=7.5)
        if stop>50:a.text(stop/2,i,str(stop),ha="center",va="center",color="white",size=8,weight="bold")
        else:a.text(stop/2,i+.48,str(stop),ha="center",va="center",color=AMBER,size=7.4,weight="bold")
        a.text(stop+cont/2,i,str(cont),ha="center",va="center",color="white",size=8,weight="bold")
    for x,label,c in [(.19,"STOP",AMBER),(.35,"CONTINUE",TEAL)]:
        box(fig,x,.39,.017,.023,c,radius=.003);text(fig,x+.024,.401,label,7.2,va="center")
    text(fig,.018,.30,"c   Can the model rank recoverable errors?",8.5,weight="bold")
    for x,key in [(.018,"rescue"),(.277,"spoil")]:
        p=r["first_step_predictions"][key];box(fig,x,.125,.242,.125,PALE)
        text(fig,x+.014,.212,key.title()+" AUC",7.5,color=MUTED)
        text(fig,x+.22,.212,f"{p['auc']:.3f}",10,weight="bold",ha="right",color=TEAL if key=="rescue" else CORAL)
        text(fig,x+.014,.155,f"Pred. {100*p['predicted_mean']:.1f}%  /  observed {100*p['realized_rate']:.1f}%",7.1)
    text(fig,.59,.77,"b   What continuation changes",8.5,weight="bold")
    text(fig,.59,.713,"485 continued questions under paired VoC",7.1,color=MUTED)
    d=r["first_step"]["voc"]["continued"]["fixed384_transitions"]
    b=fig.add_axes([.66,.24,.30,.37]);b.axis("off");b.set(xlim=(-.5,1.5),ylim=(1.5,-.5))
    entries=[(0,0,"unchanged_wrong","Both wrong",PALE,MUTED),(1,0,"spoil","Spoil","#FAE8EB",CORAL),
             (0,1,"rescue","Rescue","#DBF0ED",TEAL),(1,1,"unchanged_correct","Both right",PALE,MUTED)]
    assert sum(d.values())==485
    for x,y,key,label,fill,c in entries:
        b.add_patch(FancyBboxPatch((x-.465,y-.445),.93,.89,boxstyle="round,pad=0,rounding_size=.08",fc=fill,ec="white",lw=.7))
        b.text(x,y-.11,str(d[key]),ha="center",va="center",size=14,weight="bold",color=c)
        b.text(x,y+.23,label,ha="center",va="center",size=7.4,color=c)
    for x,s in [(0,"Wrong"),(1,"Correct")]:b.text(x,-.6,s,ha="center",size=7.1)
    for y,s in [(0,"Wrong"),(1,"Correct")]:b.text(-.59,y,s,ha="right",va="center",size=7.1)
    text(fig,.81,.675,"Immediate STOP",7.1,color=MUTED,ha="center")
    text(fig,.57,.42,"Continue",7.1,color=MUTED,rotation=90,ha="center")
    note(fig,"The matrix compares immediate finalization with continuation to cap 384 on the same questions.\nRescue AUC is near 0.5: allocating more compute is not evidence of reliable recoverability ranking.")
    save(fig,out,"first-checkpoint",{k:r[k] for k in ["first_step","first_step_predictions"]})


def draw(out):
    out.mkdir(parents=True,exist_ok=True);setup()
    base="artifacts/repeated-pilot-20261114/run-20261114-rtx3090/analysis/"
    r=read(base+"RESULTS.json");a=read(base+"pilot-audit/AUDIT.json");cv=read(base+"pilot-audit/training-cv.json")
    assert r["status"]=="complete_real_audited" and a["status"]=="audited" and not a["fixture_only"]
    metrics={x["policy"]:x for x in rows(base+"policy-metrics.csv")}
    primary(metrics,out);contrasts(r,a,out);budgets(r,a,out)
    control=read("artifacts/repeated-training-signal-20261114/DIAGNOSTIC.json")
    diagnostics(a,cv,control,out)
    screen(read("artifacts/signal-scale-20261114/run-20261114-rtx3090/RESULTS.json"),out)
    noise(read("artifacts/repeated-noise-decomposition-20261114/DIAGNOSTIC.json"),out)
    prior="artifacts/paired-flip-stopping-20261113/"
    old=read(prior+"RESULTS.json");matched(old,out)
    frontiers(old,rows(prior+"measurements.csv"),rows(prior+"all-baselines.csv"),out)
    checkpoint(old,out)
    (out/"PLOTTED_DATA.json").write_text(json.dumps(RECORDS,indent=2)+"\n")
    manifest=dict(created_utc=datetime.now(timezone.utc).isoformat(),sources=INPUTS,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),new_experiments=False,
        scientific_results_changed=False,validation_tile_order="Original archived question order, no sorting by outcome",
        text_and_layout=AUDIT,outputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir()) if p.suffix in (".pdf",".png",".svg")})
    (out/"PROVENANCE.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(dict(figures=len(AUDIT),outside=[r for r in AUDIT if r["text_outside_canvas"]]),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,default=ROOT/"artifacts/evidence-atlas-20261115")
    draw(p.parse_args().output)
