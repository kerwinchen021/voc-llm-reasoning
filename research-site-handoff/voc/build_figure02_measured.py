"""Plot the original points and the completed physical fixed-cap sweep."""

from collections import defaultdict
import fcntl
from hashlib import sha256
import json
from math import ceil, floor
from pathlib import Path
import sys

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

from build_figure02 import CANDIDATE, GRID, GUIDE, INK, REFERENCE, ROUTE, SEEDS, build_data, file_json


def upper_hull(points):
    """Return non-dominated fixed controls with increasing cost and decreasing slope."""
    by_cost=defaultdict(list)
    for point in points:
        by_cost[point["cost"]].append(point)
    result=[]
    for cost in sorted(by_cost):
        point=max(by_cost[cost],key=lambda row:row["accuracy"])
        if result and point["accuracy"]<=result[-1]["accuracy"]:
            continue
        while len(result)>=2:
            a,b=result[-2:]
            old=(b["accuracy"]-a["accuracy"])*(point["cost"]-b["cost"])
            new=(point["accuracy"]-b["accuracy"])*(b["cost"]-a["cost"])
            if old>new:
                break
            result.pop()
        result.append(point)
    return result


def data_with_sweep(root):
    folder=root/"mmlupro-budget-frontier-live"
    state=file_json(folder/"manifest.json")
    assert (state["status"],state["states"],state["model_calls"],state["errors"])==("complete",954,2862,0)
    submitted=folder/"AUDIT.json"
    measured=file_json(submitted)
    assert measured["states"]==954 and len(measured["batches"])==120
    assert measured["registration"]==state["registration"]
    for path,digest in measured["batches"].items():
        assert sha256((folder/"batches"/path).read_bytes()).hexdigest()==digest
    result=build_data(root)
    result["sources"][str(submitted.relative_to(root))]=sha256(submitted.read_bytes()).hexdigest()
    result["scope"]="Same 477 exposed development questions per seed. Five fixed physical controls, one physical registered route, one marked development replay. The fixed-control envelope joins measured endpoints as expected mixtures."
    for seed in SEEDS:
        row=result["seeds"][seed]
        fixed=[]
        for label,source in measured["by_seed"][seed].items():
            assert source["n"]==row["n"]==477
            fixed.append(dict(label=label,cost=source["total_per_question"],accuracy=source["accuracy_pct"],
                correct=source["correct"],generated_per_question=source["generated_per_question"],
                seconds_per_question=source["seconds_per_question"]))
        row["controls"]=fixed
        row["envelope"]=upper_hull(fixed)
        row["reference_cost_at_replay_accuracy"]=None
        y=row["points"]["witness_replay"]["accuracy"]
        if y==row["envelope"][0]["accuracy"]:
            row["reference_cost_at_replay_accuracy"]=row["envelope"][0]["cost"]
        for a,b in zip(row["envelope"],row["envelope"][1:]):
            if a["accuracy"]<y<=b["accuracy"]:
                w=(y-a["accuracy"])/(b["accuracy"]-a["accuracy"])
                row["reference_cost_at_replay_accuracy"]=a["cost"]+w*(b["cost"]-a["cost"])
    return result


def draw(data,path):
    c=Canvas(str(path),pagesize=(835,418),invariant=True)
    c.setTitle("Five measured fixed policies and routed comparisons on 477 paired questions")
    interior=tuple(data["seeds"][v] for v in SEEDS)
    points=[item for row in interior for item in (*row["controls"],*row["points"].values())]
    start=int(floor((min(p["cost"] for p in points)-125)/100)*100)
    end=int(ceil((max(p["cost"] for p in points)+125)/100)*100)
    low=int(floor((min(p["accuracy"] for p in points)-1.0)/2)*2)
    high=int(ceil((max(p["accuracy"] for p in points)+1.0)/2)*2)
    lefts=(65,459)
    width,height,bot=326,262,87

    def line(x,y,nx,ny,color,weight=.7,dashes=()):
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(weight)
        c.setDash(dashes)
        c.line(x,y,nx,ny)
        c.setDash()

    def text(x,y,content,size=9.5,color=INK,bold=False,center=False):
        c.setFillColor(HexColor(color))
        c.setFont("Helvetica-Bold" if bold else "Helvetica",size)
        (c.drawCentredString if center else c.drawString)(x,y,content)

    def mark(x,y,color,style):
        c.setFillColor(HexColor(color))
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(1.3)
        if style=="fixed":
            c.circle(x,y,3.6,stroke=1,fill=1)
        elif style=="routed":
            c.rect(x-4,y-4,8,8,stroke=1,fill=0)
        else:
            p=c.beginPath()
            p.moveTo(x,y+5)
            p.lineTo(x+5,y)
            p.lineTo(x,y-5)
            p.lineTo(x-5,y)
            p.close()
            c.drawPath(p,stroke=1,fill=1)

    for left,seed,record in zip(lefts,SEEDS,interior,strict=True):
        def px(v): return left+(v-start)*width/(end-start)
        def py(v): return bot+(v-low)*height/(high-low)
        text(left,bot+height+22,"Seed "+seed,14,bold=True)
        for y in range(low,high+1,2):
            line(left,py(y),left+width,py(y),GRID)
            text(left-25,py(y)-3,str(y),9,GUIDE)
        step=200 if end-start<=1300 else 400
        for x in range(ceil(start/step)*step,end+1,step):
            line(px(x),bot,px(x),bot-4,GUIDE)
            text(px(x),bot-16,f"{x:,}",9,GUIDE,center=True)
        line(left,bot,left+width,bot,GUIDE)
        line(left,bot,left,bot+height,GUIDE)
        for a,b in zip(record["envelope"],record["envelope"][1:]):
            line(px(a["cost"]),py(a["accuracy"]),px(b["cost"]),py(b["accuracy"]),REFERENCE,1.5,(4,3))
        for row in record["controls"]:
            x,y=px(row["cost"]),py(row["accuracy"])
            mark(x,y,REFERENCE,"fixed")
            short=row["label"].removeprefix("Fixed v60/")
            dx,dy={"Original70":(-24,10),"224":(0,-15),"320":(0,-15),"384":(0,10),"512":(0,10)}[short]
            text(x+dx,y+dy,short,9,REFERENCE,True,True)
        for name,color,style in (("registered_route",ROUTE,"routed"),("witness_replay",CANDIDATE,"replay")):
            row=record["points"][name]
            mark(px(row["cost"]),py(row["accuracy"]),color,style)
        text(left+width/2,bot-36,"Full tokens per question",11,center=True)
    c.saveState()
    c.translate(19,211)
    c.rotate(90)
    text(0,0,"Accuracy (%)",11,center=True)
    c.restoreState()
    for x,color,style,label in ((55,REFERENCE,"fixed","Fixed controls (measured)"),
                                (460,ROUTE,"routed","Registered route (measured)"),
                                (660,CANDIDATE,"replay","Witness route (replay)")):
        mark(x,30,color,style)
        text(x+12,27,label,10,color)
    line(252,30,270,30,REFERENCE,1.5,(4,3))
    text(277,27,"Fixed envelope (mixtures)",10,REFERENCE)
    c.showPage()
    c.save()


if __name__=="__main__":
    root,output=map(Path,sys.argv[1:3])
    if "--wait" in sys.argv[3:]:
        with (root/"mmlupro-budget-frontier-live"/"worker.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
    data=data_with_sweep(root)
    output.mkdir(exist_ok=True,parents=True)
    draw(data,output/"figure-02-measured-r4.pdf")
    (output/"figure-02-measured-r4-data.json").write_text(json.dumps(data,indent=2)+"\n")
