"""Create the diagram of the implemented paired stopping controller."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path("paper/icml2027/figures")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})
fig, ax = plt.subplots(figsize=(12, 6.6))
fig.patch.set_facecolor("white")
ax.set(xlim=(0, 12), ylim=(0, 6.6))
ax.axis("off")
navy, blue, teal, muted = "#142C46", "#2563A6", "#087F8C", "#607286"

def box(x,y,w,h,title,body,color=blue):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.04,rounding_size=0.12",
                               facecolor="#F4F7FB",edgecolor=color,linewidth=1.25))
    ax.text(x+w/2,y+h-.25,title,ha="center",va="top",color=color,weight="bold",fontsize=11)
    ax.text(x+w/2,y+h/2-.13,body,ha="center",va="center",color=navy,fontsize=9.5,linespacing=1.55)

def arrow(a,b,label=None):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=14,color=muted,linewidth=1.2))
    if label:
        ax.text((a[0]+b[0])/2,(a[1]+b[1])/2+.12,label,ha="center",va="bottom",fontsize=9,color=muted)

ax.text(.25,6.23,"OFFLINE  /  SAME-PREFIX LEARNING",weight="bold",color=blue,fontsize=12)
box(.25,4.35,2.6,1.5,"Frozen LLM","Question + reasoning prefix\nFork identical prefixes")
box(3.25,4.35,2.6,1.5,"Paired outcomes","STOP now / CONTINUE\nCorrectness + full tokens")
box(6.25,4.35,2.6,1.5,"Value head","Rescue / spoil probabilities\nTraining-stage cost means")
box(9.25,4.35,2.5,1.5,"Validate and lock","Select threshold and cap\nFreeze deployment recipe")
for a,b in [((2.85,5.1),(3.25,5.1)),((5.85,5.1),(6.25,5.1)),((8.85,5.1),(9.25,5.1))]: arrow(a,b)
ax.plot([.25,11.75],[3.87,3.87],color="#D9E2EE",lw=1)
ax.text(.25,3.47,"ONLINE  /  CHECKPOINT DECISIONS",weight="bold",color=teal,fontsize=12)
box(.25,1.37,2.6,1.5,"Causal state features","Question + prefix + budget\nNo future-answer access",teal)
box(3.5,1.37,3.35,1.5,"Value of continuing",r"$\hat r(s)-\hat d(s)-\lambda\,\widehat{\Delta T}(s)/1024$"+"\nCompare with validated threshold",teal)
box(7.65,2.07,3.7,.88,"STOP","Generate the full final answer",teal)
box(7.65,.68,3.7,.88,"CONTINUE","Generate one 128-token chunk",teal)
arrow((2.85,2.12),(3.5,2.12))
arrow((6.85,2.12),(7.65,2.5))
arrow((6.85,2.12),(7.65,1.1))
ax.plot([7.65,1.55,1.55],[1.1,1.1,1.37],color=muted,lw=1.1)
ax.text(4.5,.80,"Recompute at the next checkpoint",ha="center",color=muted,fontsize=9)
ax.text(.25,.2,"All methods: same backbone, prompts, decoding, batch order and eager engine. Count reasoning + final-answer tokens.",color=muted,fontsize=10)
fig.savefig(OUT/"architecture.png",dpi=220,bbox_inches="tight",pad_inches=.12)
fig.savefig(OUT/"architecture.pdf",bbox_inches="tight",pad_inches=.12)
plt.close(fig)
