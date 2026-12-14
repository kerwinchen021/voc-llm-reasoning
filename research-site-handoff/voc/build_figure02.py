"""Draw a new Figure 2 review candidate from the verified 477-question ledgers."""

from hashlib import sha256
import json
from pathlib import Path
import sys

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas


SEEDS=("103303","103307")
INK="#192436"
REFERENCE="#32557f"
CANDIDATE="#007a65"
ROUTE="#bd6e38"
GUIDE="#637983"
GRID="#dbe3ec"


def file_json(path):
    return json.loads(path.read_text())


def build_data(root):
    control=root/"mmlupro-477-route-confirmation"/"AUDIT.json"
    short=root/"mmlupro-477-full-batch-development"/"AUDIT.json"
    witness=root/"mmlupro-exact-witness-development"/"AUDIT.json"
    old=file_json(control)["by_seed"]
    fixed=file_json(short)
    candidate=file_json(witness)["results"]["nested"]["witness_and_draft"]["by_seed"]
    counts={seed:[0,0,0] for seed in SEEDS}
    for filename,expected in fixed["batch_hashes"].items():
        path=short.parent/"batches"/filename
        assert sha256(path.read_bytes()).hexdigest()==expected
        batch=file_json(path)
        subtotal=counts[str(batch["seed"])]
        subtotal[0]+=len(batch["ids"])
        subtotal[1]+=sum(row["correct"] for row in batch["rows"])
        subtotal[2]+=batch["generated"]+batch["submitted"]
    data={"sources":{str(p.relative_to(root)):sha256(p.read_bytes()).hexdigest() for p in (control,short,witness)},
          "scope":"Same 477 development questions per seed. Baselines and registered route are measured; witness route is nested held-batch replay.",
          "x":"Full token cost per question, including all repeated submitted input and full generated charges.",
          "seeds":{}}
    for seed in SEEDS:
        n,hits,tokens=counts[seed]
        ref=old[seed]["original70"]
        registered=old[seed]["choice_route"]
        result=candidate[seed]
        by={"v60":{"cost":tokens/n,"correct":hits},
            "original70":{"cost":ref["total_per_question"],"correct":ref["correct"]},
            "registered_route":{"cost":registered["total_per_question"],"correct":registered["correct"]},
            "witness_replay":{"cost":result["total_per_question"],"correct":result["correct"]}}
        assert n==ref["questions"]==result["n"]==477 and hits==fixed["by_seed"][seed]["v60_readout_correct"]
        for row in by.values():
            row["accuracy"]=row["correct"]*100/n
        line=[by["v60"],by["original70"]]
        target=by["witness_replay"]["accuracy"]
        assert line[0]["cost"]<line[1]["cost"] and line[0]["accuracy"]<line[1]["accuracy"]
        if line[0]["accuracy"]<=target<=line[1]["accuracy"]:
            share=(target-line[0]["accuracy"])/(line[1]["accuracy"]-line[0]["accuracy"])
            marker=line[0]["cost"]+share*(line[1]["cost"]-line[0]["cost"])
        else:
            marker=None
        data["seeds"][seed]={"n":n,"points":by,"reference_cost_at_replay_accuracy":marker}
    return data


def draw(data,path):
    canvas=Canvas(str(path),pagesize=(790,395),invariant=True)
    lefts=(61,435)
    width,height,bottom=302,249,83
    xmin,xmax=1125,1860
    ymin,ymax=32.,42.
    def stroke(color):
        canvas.setStrokeColor(HexColor(color))
    def fill(color):
        canvas.setFillColor(HexColor(color))
    def line(x1,y1,x2,y2,color,thickness=.8,dash=()):
        stroke(color)
        canvas.setLineWidth(thickness)
        canvas.setDash(dash)
        canvas.line(x1,y1,x2,y2)
        canvas.setDash()
    def label(x,y,raw,size=11,color=INK,bold=False,center=False):
        fill(color)
        canvas.setFont("Helvetica-Bold" if bold else "Helvetica",size)
        (canvas.drawCentredString if center else canvas.drawString)(x,y,raw)
    def point(x,y,color,shape):
        stroke(color)
        fill(color)
        canvas.setLineWidth(1.4)
        if shape=="circle":
            canvas.circle(x,y,4.1,stroke=1,fill=1)
        elif shape=="diamond":
            diamond=canvas.beginPath()
            diamond.moveTo(x,y+5)
            for a,b in ((x+5,y),(x,y-5),(x-5,y)):
                diamond.lineTo(a,b)
            diamond.close()
            canvas.drawPath(diamond,stroke=1,fill=1)
        else:
            canvas.rect(x-4,-4+y,8,8,stroke=1,fill=0)
    for idx,(seed,left) in enumerate(zip(SEEDS,lefts,strict=True)):
        def x(cost): return left+(cost-xmin)*width/(xmax-xmin)
        def y(accuracy): return bottom+(accuracy-ymin)*height/(ymax-ymin)
        row=data["seeds"][seed]
        opt=row["points"]
        label(left,bottom+height+19,"Seed "+seed,13,bold=True)
        for tick in (32,34,36,38,40,42):
            level=y(tick)
            line(left,level,left+width,level,GRID,.55)
            label(left-24,level-3,str(tick),10,GUIDE)
        for tick in (1200,1400,1600,1800):
            where=x(tick)
            line(where,bottom,where,bottom-4,GUIDE,.7)
            label(where,bottom-17,f"{tick:,}",10,GUIDE,center=True)
        line(left,bottom,left+width,bottom,GUIDE,.9)
        line(left,bottom,left,bottom+height,GUIDE,.9)
        p,q=opt["v60"],opt["original70"]
        line(x(p["cost"]),y(p["accuracy"]),x(q["cost"]),y(q["accuracy"]),REFERENCE,1.7,(5,3))
        for key,color,shape in (("v60",REFERENCE,"circle"),("original70",REFERENCE,"circle"),
                               ("registered_route",ROUTE,"square"),("witness_replay",CANDIDATE,"diamond")):
            observed=opt[key]
            px,py=x(observed["cost"]),y(observed["accuracy"])
            if key=="witness_replay" and row["reference_cost_at_replay_accuracy"] is not None:
                ref_x=x(row["reference_cost_at_replay_accuracy"])
                line(px,py,ref_x,py,CANDIDATE,1.1,(2,3))
                stroke(CANDIDATE)
                canvas.circle(ref_x,py,3.1,stroke=1,fill=0)
            point(px,py,color,shape)
            if key in ("v60","original70"):
                text="Fixed v60" if key=="v60" else "Original70"
                label(px+(-18 if key=="v60" else -52),py+(9 if key=="original70" else -17),text,9,REFERENCE,bold=True)
        label(left+width/2,bottom-35,"Full tokens per question",11,INK,center=True)
    canvas.saveState()
    canvas.translate(18,208)
    canvas.rotate(90)
    label(0,0,"Accuracy (%)",11,INK,center=True)
    canvas.restoreState()
    legend_y=22
    line(71,legend_y+3,104,legend_y+3,REFERENCE,1.6,(5,3))
    label(112,legend_y,"Reference envelope",10,REFERENCE,bold=True)
    point(300,legend_y+3,ROUTE,"square")
    label(311,legend_y,"Registered route (measured)",10,ROUTE)
    point(520,legend_y+3,CANDIDATE,"diamond")
    label(531,legend_y,"Witness route (development replay)",10,CANDIDATE)
    canvas.setTitle("Accuracy and full token cost on 477 paired development questions")
    canvas.showPage()
    canvas.save()


if __name__=="__main__":
    root,output=map(Path,sys.argv[1:])
    output.mkdir(parents=True,exist_ok=True)
    data=build_data(root)
    draw(data,output/"figure-02-frontier.pdf")
    (output/"figure-02-frontier-data.json").write_text(json.dumps(data,indent=2)+"\n")
