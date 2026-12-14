"""Editable, vector schematic of the frozen repeated fixed-plan workflow."""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle, Circle, PathPatch
from matplotlib.path import Path as MPath
from matplotlib import font_manager

INK = "#203347"
MUTED = "#647588"
LINE = "#A9B6C2"
LIGHT = "#E4EAF0"
BLUE = "#446C96"
TEAL = "#16857E"
AMBER = "#C48A42"
CORAL = "#C86670"
WHITE = "#FFFFFF"


def draw(output):
    output.mkdir(parents=True, exist_ok=True)
    family = "Arial"
    try:
        font_manager.findfont(font_manager.FontProperties(family=family), fallback_to_default=False)
    except ValueError:
        family = "DejaVu Sans"
    plt.rcParams.update({
        "font.family": family, "font.size": 7.4, "text.color": INK,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "mathtext.fontset": "dejavusans", "axes.unicode_minus": False,
        "savefig.facecolor": WHITE,
    })
    fig = plt.figure(figsize=(6.75, 3.515625), facecolor=WHITE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1440), ylim=(750, 0))
    ax.set_axis_off()
    labels = []

    def text(x, y, s, size=7.4, weight="normal", color=INK, ha="left", va="center", **kwargs):
        t = ax.text(x, y, s, fontsize=size, fontweight=weight, color=color,
                    ha=ha, va=va, linespacing=1.12, **kwargs)
        labels.append((s, t))
        return t

    def line(points, color=LINE, lw=.7, dashed=False, zorder=1):
        ax.plot(*zip(*points), color=color, lw=lw,
                solid_capstyle="round", linestyle=(0, (3, 3)) if dashed else "-",
                zorder=zorder)

    def arrow(start, end, color=LINE, lw=.8, dashed=False, scale=6.5):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=scale,
                                    color=color, linewidth=lw, shrinkA=0, shrinkB=0,
                                    linestyle=(0, (3, 3)) if dashed else "-", zorder=2))

    def box(x, y, w, h, fill=WHITE, edge=LIGHT, radius=7, lw=.65, zorder=1):
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                          linewidth=lw, edgecolor=edge, facecolor=fill, zorder=zorder)
        ax.add_patch(p)
        return p

    def tokens(x, y, n, color, w=12, h=17, gap=5, alpha=1):
        for i in range(n):
            ax.add_patch(FancyBboxPatch((x+i*(w+gap), y), w, h,
                         boxstyle="round,pad=0,rounding_size=2.5",
                         facecolor=color, edgecolor="none", alpha=alpha))
        return x+n*w+(n-1)*gap

    def document(cx, cy, w=54, h=67, accent=BLUE, label=None):
        x, y = cx-w/2, cy-h/2
        fold = w*.24
        vertices = [(x,y),(x+w-fold,y),(x+w,y+fold),(x+w,y+h),(x,y+h),(x,y)]
        ax.add_patch(PathPatch(MPath(vertices,[MPath.MOVETO]+[MPath.LINETO]*4+[MPath.CLOSEPOLY]),
                               facecolor=WHITE,edgecolor=accent,lw=.85,joinstyle="round"))
        line([(x+w-fold,y),(x+w-fold,y+fold),(x+w,y+fold)],accent,.65)
        if label:
            text(cx, cy+3, label, size=13 if label=="Q" else 7.8, color=accent, ha="center")
        else:
            for dy, length in ((.40,.55),(.57,.55),(.74,.36)):
                line([(x+w*.20,y+h*dy),(x+w*(.20+length),y+h*dy)],accent,.7)

    def lock(cx, cy, scale=1, color=INK, fill=WHITE):
        w, h = 30*scale, 24*scale
        # An open-bottom shackle is distinct from the rectangular lock body.
        verts=[(cx-w*.30,cy-h*.08),(cx-w*.30,cy-h*.82),
               (cx+w*.30,cy-h*.82),(cx+w*.30,cy-h*.08)]
        codes=[MPath.MOVETO,MPath.CURVE4,MPath.CURVE4,MPath.CURVE4]
        ax.add_patch(PathPatch(MPath(verts,codes),fill=False,edgecolor=color,lw=.95))
        box(cx-w/2,cy-h*.10,w,h,fill,color,radius=3,lw=.9,zorder=3)
        ax.add_patch(Circle((cx,cy+h*.31),2.0*scale,color=color,zorder=4))
        line([(cx,cy+h*.35),(cx,cy+h*.55)],color,.75,zorder=5)

    # Panel a: pictorial branching, supervised targets, and learned heads.
    text(20, 30, "a", 11, "bold")
    text(56, 30, "Learn from paired counterfactual futures", 10.1, "bold")
    text(1420, 30, "96 training questions  /  4 repeats per action", 7.1, color=MUTED, ha="right")
    box(16, 62, 1408, 248, "#F7FAFC", "#F7FAFC", radius=10, lw=0)

    text(120, 86, "Shared prefix", 7.8, "bold", ha="center")
    document(120, 153, 70, 82, BLUE, "Q")
    tokens(47, 218, 7, BLUE, w=16, h=18, gap=5)
    text(120, 260, "At most 128 tokens", 7.1, ha="center")
    text(120, 285, "Identical token IDs", 7.0, color=MUTED, ha="center")

    line([(220, 185), (251,185)], BLUE, .8)
    line([(251,124), (251,274)], BLUE, .8)
    for y in (124,199,274):
        arrow((251,y),(278,y), BLUE,.8)
    for label, cy, extra in (("STOP",124,0),("CONTINUE TO 256",199,4),("CONTINUE TO 384",274,8)):
        text(287, cy-27, label, 7.3, "bold", TEAL if not extra else AMBER)
        tokens(287,cy-8,4,BLUE)
        end=350
        if extra:
            end=tokens(373,cy-8,extra,AMBER,w=12,h=17,gap=5)
            line([(355,cy),(366,cy)],LINE,.65)
        arrow((end+7,cy),(548,cy),LINE,.65,scale=5)
        document(571,cy,38,45,MUTED,"Y,T")
        text(604,cy,"×4",7.5,"bold",MUTED)
        line([(631,cy),(657,cy)],LINE,.7)
    line([(657,124),(657,274)],LINE,.7)
    arrow((657,199),(699,199),LINE,.85)

    text(859,78,"Paired supervision",7.8,"bold",ha="center")
    text(879,107,"STOP outcome",7.0,color=MUTED,ha="center")
    text(821,136,r"$Y_0=0$",7.1,ha="center")
    text(946,136,r"$Y_0=1$",7.1,ha="center")
    text(734,186,r"$Y_a=0$",7.0,ha="right")
    text(734,250,r"$Y_a=1$",7.0,ha="right")
    for x,y,fill,label,color in (
        (765,158,"#E9EEF3","Both wrong",MUTED),
        (890,158,"#FAE8EB","Spoil",CORAL),
        (765,222,"#DBF0ED","Rescue",TEAL),
        (890,222,"#E9EEF3","Both right",MUTED)):
        box(x,y,112,56,fill,fill,radius=5,lw=0)
        text(x+56,y+28,label,7.2,"bold" if label in ("Rescue","Spoil") else "normal",color,ha="center")
    text(878,292,r"Full-token targets: $T_0,\ T_{256},\ T_{384}$",7.0,ha="center",color=MUTED)
    arrow((1013,199),(1066,199),LINE,.85)

    box(1080,108,324,175,WHITE,"#C9D8E1",radius=8,lw=.75)
    text(1242,134,"Predict benefit and cost",8.0,"bold",ha="center")
    ax.add_patch(Circle((1101,173),4,facecolor=TEAL,edgecolor="none"))
    text(1117,173,"Correctness gain",7.2)
    text(1351,173,r"$\hat r_a-\hat d_a$",8.8,ha="center",color=TEAL)
    ax.add_patch(Circle((1101,225),4,facecolor=AMBER,edgecolor="none"))
    text(1117,225,"Full output cost",7.2)
    text(1351,225,r"$\hat T_a$",9.1,ha="center",color=AMBER)
    line([(1098,247),(1386,247)],LIGHT,.55)
    text(1242,266,"Fold-local model fitting",7.0,color=MUTED,ha="center")

    # Validation is a separate information boundary and policy-freezing step.
    arrow((1242,285),(1242,330),LINE,.8)
    box(20,334,1384,64,"#F2F1F7","#F2F1F7",radius=9,lw=0)
    lock(58,361,.85,"#706783","#F2F1F7")
    text(94,354,"Validation only",7.6,"bold",color="#5B526C")
    text(94,378,"48 questions, 2 repeats",7.0,color=MUTED)
    arrow((355,366),(405,366),"#9E97AD",.75)
    text(431,366,"Choose token price and budget recipes",7.7)
    arrow((851,366),(909,366),"#9E97AD",.75)
    lock(950,361,.72,"#706783","#F2F1F7")
    text(989,366,"Freeze model and policy",8.0,"bold",color="#5B526C")
    line([(1242,400),(1242,422),(859,422),(859,465)],"#9E97AD",.75,True)
    arrow((859,465),(859,478),"#9E97AD",.75)

    # Panel b describes offline sealed evaluation, not measured deployment latency.
    text(20,451,"b",11,"bold")
    text(56,451,"Choose once, before outcomes are observed",9.8,"bold")
    text(1420,451,"96 evaluation questions  /  2 repeats",7.1,color=MUTED,ha="right")

    text(124,496,"Observed state",7.8,"bold",ha="center")
    text(62,552,r"$s$",20,ha="center",color=BLUE)
    tokens(96,541,5,BLUE,w=16,h=22,gap=6)
    text(124,600,"Causal numeric features",7.1,ha="center")
    text(124,624,"+ optional hidden state",7.1,ha="center",color=MUTED)
    arrow((224,559),(273,559),LINE,.85)

    box(286,488,400,154,"#EDF7F5","#A9CEC8",radius=9,lw=.7)
    text(486,512,"Incremental action value",8.2,"bold",TEAL,ha="center")
    text(486,558,r"$\hat g_a(s)=\hat r_a-\hat d_a-\lambda\,\widehat{\Delta T}_a/1024$",
         9.3,ha="center")
    text(486,605,"Benefit minus full-token cost",7.0,color=MUTED,ha="center")
    arrow((698,559),(730,559),LINE,.85)

    text(860,499,"Choose one plan",7.8,"bold",ha="center")
    for x,label,color,fill in ((744,"STOP",TEAL,"#EFF8F6"),(826,"256",AMBER,"#FCF6ED"),(908,"384",AMBER,"#FCF6ED")):
        box(x,536,72,36,fill,color,radius=5,lw=.65)
        text(x+36,554,label,7.5,"bold",color,ha="center")
    text(860,601,r"$a^\star=\mathrm{argmax}_a\,\hat g_a(s)$",8.3,ha="center")
    text(860,643,r"STOP has value $\hat g_0=0$",7.0,color=MUTED,ha="center")
    arrow((990,559),(1043,559),LINE,.85)

    document(1091,548,53,64,MUTED)
    lock(1091,545,1.15,INK,WHITE)
    text(1091,597,"Seal",8.0,"bold",ha="center")
    text(1091,622,"Choices + hashes",7.0,color=MUTED,ha="center")
    arrow((1131,559),(1237,559),LINE,.85)
    line([(1191,512),(1191,645)],"#B7C1CB",.7,True)
    text(1191,489,"Outcome barrier",7.0,color=MUTED,ha="center")

    document(1325,547,58,70,BLUE)
    text(1325,598,"Acquire outcomes",7.6,"bold",ha="center")
    text(1325,623,"Then audit and score",7.0,color=MUTED,ha="center")

    # Compact color key and fixed operational parameters, with no performance marks.
    line([(20,674),(1404,674)],LIGHT,.6)
    tokens(22,695,1,BLUE,w=13,h=13)
    text(45,702,"observed prefix",7.0,color=MUTED)
    tokens(230,695,1,AMBER,w=13,h=13)
    text(253,702,"extra reasoning",7.0,color=MUTED)
    text(1420,702,"Frozen Qwen3-0.6B  |  Final-answer allowance: 4,096 tokens per action",
         7.0,color=MUTED,ha="right")
    text(20,733,"Token strips and outcome symbols are schematic; all reasoning and final-answer tokens are counted.",
         7.0,color=MUTED)

    fig.canvas.draw()
    canvas = fig.get_window_extent()
    text_boxes=[]
    for s, t in labels:
        b=t.get_window_extent(fig.canvas.get_renderer())
        assert b.x0>=canvas.x0-1 and b.x1<=canvas.x1+1 and b.y0>=canvas.y0-1 and b.y1<=canvas.y1+1, s
        text_boxes.append(dict(text=s,bbox=[round(v,2) for v in b.bounds]))
    # Formula ascenders and subscripts need more vertical room than prose.
    for i, first in enumerate(text_boxes):
        x, y, w, h = first["bbox"]
        for second in text_boxes[i+1:]:
            u, v, s, t = second["bbox"]
            assert not (min(x+w,u+s)>max(x,u) and min(y+h,v+t)>max(y,v)), (first["text"], second["text"])
    name = "repeated-fixed-plan-workflow"
    for ext in ("pdf","svg","png"):
        kw={"dpi":420} if ext=="png" else {}
        fig.savefig(output/f"{name}.{ext}",**kw)
    svg = output/f"{name}.svg"
    svg.write_text("\n".join(row.rstrip() for row in svg.read_text().splitlines())+"\n")
    # Final-size raster is used to check legibility at a realistic reading scale.
    fig.savefig(output/f"{name}-reading-size.png",dpi=160)
    (output/"LAYOUT.json").write_text(json.dumps(dict(width_inches=6.75,height_inches=3.515625,
        font_family=family,minimum_font_pt=7.0,schematic_not_performance_data=True,
        text_in_canvas=True,text_boxes_nonoverlapping=True,text_boxes=text_boxes),indent=2)+"\n")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=Path("artifacts/repeated-workflow-20261115"))
    draw(p.parse_args().output)
