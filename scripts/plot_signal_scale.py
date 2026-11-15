"""Plot the audited development screen and its registered thresholds."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render(source, output):
    r = json.loads(source.read_text())
    if r["status"] != "audited" or r["fixture_only"] or not r["validation_answers_first_read_after_audit"]:
        raise ValueError("Require audited real results")
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9, "pdf.fonttype":42, "ps.fonttype":42,
        "axes.labelcolor":"#26364A", "text.color":"#26364A", "xtick.color":"#43536A",
        "ytick.color":"#43536A", "axes.edgecolor":"#C3CFDD"})
    fig, ax = plt.subplots(1,3,figsize=(10.3,4.4))
    fig.subplots_adjust(left=.105,right=.985,top=.69,bottom=.35,wspace=.68)
    blue, gray, orange = "#3268A8", "#7B8CA3", "#BA6D28"
    improvement = [100*r["cv"]["cv_relative_gain_mse_improvement"],
        100*(1-r["validation"]["selected"]["gain_mse"]/r["validation"]["constant"]["gain_mse"])]
    ax[0].axvline(0,color="#C3CFDD",lw=1)
    ax[0].axvline(5,color=orange,lw=1.2,ls=(0,(3,3)))
    ax[0].scatter(improvement,[0,1],s=30,c=blue,zorder=3)
    for i,x in enumerate(improvement):ax[0].annotate(f"{x:+.2f}%",(x,i),xytext=(5,8),textcoords="offset points",fontsize=8)
    ax[0].set_yticks([0,1],["Nested CV","Validation"])
    ax[0].set_xlim(min(-1,min(improvement)-.7),max(6,max(improvement)+.7))
    ax[0].set_xticks([0,2.5,5]);ax[0].set_xlabel("Gain-MSE reduction (%)")
    ax[0].set_title("a   Prediction versus constant",loc="left",fontsize=10,weight="bold",pad=15)
    for j,(metric,multiplier,label) in enumerate((("accuracy_difference",100,"Accuracy difference (pp)"),
                                                ("tokens_saved",1,"Full generated tokens saved")),start=1):
        axis=ax[j];axis.axvline(0,color=gray,lw=1)
        if j==1:axis.axvline(-1,color=orange,lw=1.2,ls=(0,(3,3)))
        endpoints=[]
        for i,key in enumerate(("constant","fixed384")):
            value=r["comparisons"][key][metric]
            mean=multiplier*value["mean"];lo,hi=np.asarray(value["ci95"])*multiplier
            axis.errorbar(mean,i,xerr=[[max(0,mean-lo)],[max(0,hi-mean)]],fmt="o",color=blue,
                          markersize=5,elinewidth=1.8,capsize=3,zorder=3)
            axis.annotate(f"{mean:+.2f}" if j==1 else f"{mean:.1f}",(mean,i),
                          xytext=(5,8),textcoords="offset points",fontsize=8)
            endpoints.extend([lo,hi])
        low=min(endpoints+[0]);high=max(endpoints+[0]);span=max(1,high-low)
        axis.set_xlim(low-.16*span,high+.2*span)
        axis.set_yticks([0,1],["vs constant","vs Fixed384"]);axis.set_xlabel(label)
    ax[1].set_title("b   Quality after stopping",loc="left",fontsize=10,weight="bold",pad=15)
    ax[2].set_title("c   Complete output cost",loc="left",fontsize=10,weight="bold",pad=15)
    for axis in ax:
        axis.set_ylim(1.55,-.55)
        axis.spines[["top","right","left"]].set_visible(False)
        axis.tick_params(axis="y",length=0,pad=5)
        axis.grid(axis="x",color="#E7EDF4",lw=.7);axis.set_axisbelow(True)
    title="Development screen: " + ("registered gate passed" if r["development_gate"]["passed"] else "registered gate not met")
    fig.text(.025,.94,title,fontsize=15,weight="bold")
    fig.text(.025,.85,f"{r['counts']['train']} training questions · {r['counts']['validation']} independent validation questions · model fixed before validation",fontsize=9,color="#60758D")
    fig.text(.105,.13,"Dashed: required 5% reduction.\nPrediction points are not confidence bounds.",fontsize=8,color="#60758D")
    fig.text(.425,.13,"Dashed: allowed −1 pp point loss.\nIntervals: question-bootstrap 95%.",fontsize=8,color="#60758D")
    fig.text(.735,.13,"Positive means fewer output tokens.\nAll final-answer tokens are included.",fontsize=8,color="#60758D")
    fig.text(.025,.025,"Development evidence; the point-estimate gate is not a statistical noninferiority guarantee.",fontsize=8,color="#60758D")
    files={}
    for extension in ("pdf","svg","png"):
        path=output/("signal-scale-screen."+extension)
        fig.savefig(path,dpi=220,facecolor="white",bbox_inches="tight",pad_inches=.12)
        files[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    plt.close(fig)
    (output/"PROVENANCE.json").write_text(json.dumps(dict(created_utc=datetime.now(timezone.utc).isoformat(),
        source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),files=files,
        notes="Recorded audited points and precomputed paired question-bootstrap intervals only; no synthetic model outcomes."),indent=2)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();render(a.source,a.output)
