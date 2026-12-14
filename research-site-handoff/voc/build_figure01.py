"""Render the frozen Original70 Q training and execution workflow for review."""

from hashlib import sha256
import json
from pathlib import Path
from math import atan2, cos, sin
import sys

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas


MODEL_SHA="5497fb1bdf98d9e0ddae4dce72768b56462b6892344aab084ec60e2d6e672baa"
PALETTE={"observed":("#235e8d","#eaf4ff"),"rollout":("#925720","#fff4e5"),
         "prediction":("#6455a0","#f3effb"),"execution":("#0f7160","#e8f6f0")}


def make(path):
    c=Canvas(str(path),pagesize=(850,444),invariant=True)
    def colors(stroke,fill):
        c.setStrokeColor(HexColor(stroke))
        c.setFillColor(HexColor(fill))
    def label(x,y,text,size,color="#1b283c",bold=False,center=False):
        c.setFillColor(HexColor(color))
        c.setFont("Helvetica-Bold" if bold else "Helvetica",size)
        (c.drawCentredString if center else c.drawString)(x,y,text)
    def card(x,y,w,h,kind,title):
        ink,tint=PALETTE[kind]
        colors(ink,tint)
        c.setLineWidth(1.15)
        c.roundRect(x,y,w,h,11,stroke=1,fill=1)
        label(x+13,y+h-25,title,15,ink,True)
        return ink,tint
    def wire(x1,y1,x2,y2,arrow=True,color="#53677b"):
        colors(color,color)
        c.setLineWidth(1.25)
        c.line(x1,y1,x2,y2)
        if arrow:
            r=atan2(y2-y1,x2-x1)
            tip=c.beginPath();tip.moveTo(x2,y2)
            tip.lineTo(x2-7*cos(r)+3*sin(r),y2-7*sin(r)-3*cos(r))
            tip.lineTo(x2-7*cos(r)-3*sin(r),y2-7*sin(r)+3*cos(r))
            tip.close();c.drawPath(tip,stroke=0,fill=1)
    c.setTitle("Original70 Q: repeated rollout training and frozen deployment")
    label(27,405,"Offline training",16,"#1b283c",True)
    label(27,188,"Frozen inference",16,"#1b283c",True)
    wire(37,209,812,209,False,"#d4deea")

    ink,_=card(26,235,151,152,"observed","Shared prefix")
    colors(ink,"#ffffff");c.roundRect(45,279,40,45,3,stroke=1,fill=1)
    for i in range(3): wire(51,313-8*i,78,313-8*i,False,ink)
    for i in range(3):
        colors(ink,"#ffffff");c.roundRect(95+i*17,294,13,13,2,stroke=1,fill=1)
    label(42,253,"Question + observed tokens",9.2)

    ink,_=card(200,235,203,152,"rollout","Repeated rollouts")
    for index,action in enumerate(("STOP","CONTINUE","VERIFY","RESTART")):
        y=335-index*19
        label(220,y-3,action,10,ink,True)
        for i in range(4):
            colors(ink,"#ffffff");c.circle(314+i*18,y,3.9,stroke=1,fill=1)
    label(220,249,"4 completions for each eligible action",9.7)

    ink,_=card(426,235,169,152,"rollout","Training targets")
    label(443,329,"Answer correctness",10,ink,True)
    label(443,310,"Generated-token cost",10,ink,True)
    label(443,284,"Utility = correct",12)
    label(443,267,"- 0.10 x tokens / 1,024",11)
    label(443,248,"Value fit + weighted ranking",9.2)

    ink,_=card(618,235,205,152,"prediction","Original70 Q ensemble")
    for i in range(5):
        colors(ink,"#ffffff");c.roundRect(643+i*30,303,23,23,4,stroke=1,fill=1)
        label(654+i*30,310,str(i+1),10,ink,True,True)
    label(639,279,"Five bootstrapped linear heads",10.4)
    label(639,257,"70 training questions",10.4)
    for a,b in ((177,200),(403,426),(595,618)):
        wire(a+2,311,b-2,311)

    ink,_=card(26,43,151,111,"observed","Observed state")
    for i in range(4):
        colors(ink,"#ffffff");c.roundRect(45+i*25,87,18,14,2,stroke=1,fill=1)
    label(43,62,"Prefix and available budget",9.6)

    ink,_=card(200,43,203,111,"prediction","Five head scores")
    for i in range(5):
        colors(ink,"#ffffff");c.roundRect(225+i*29,87,21,14,2,stroke=1,fill=1)
    label(222,62,"Use the frozen ensemble",10)

    ink,_=card(426,43,169,111,"prediction","Select action")
    label(446,94,"Mean score per action",11,ink,True)
    label(446,68,"Max over eligible actions",10)

    ink,_=card(618,43,205,111,"execution","Run the chosen action")
    colors(ink,"#ffffff");c.roundRect(639,71,28,24,4,stroke=1,fill=1)
    arc=c.beginPath();arc.moveTo(646,95);arc.curveTo(646,112,660,112,660,95);c.drawPath(arc,stroke=1,fill=0)
    label(682,88,"Frozen language model",10,ink,True)
    label(682,67,"Answer and token ledger",10)
    for a,b in ((177,200),(403,426),(595,618)):
        wire(a+2,99,b-2,99)
    ink,_=PALETTE["prediction"]
    wire(712,235,712,220,False,ink)
    wire(712,220,303,220,False,ink)
    wire(303,220,303,154,True,ink)
    label(479,224,"Frozen checkpoint",9,ink)

    for x,key,title in ((58,"observed","Observed"),(237,"rollout","Training evidence"),
                        (448,"prediction","Q and decision"),(661,"execution","Frozen execution")):
        ink,tint=PALETTE[key]
        colors(ink,tint);c.roundRect(x,17,12,10,3,stroke=1,fill=1)
        label(x+18,17,title,9.5,ink)
    c.showPage();c.save()


if __name__=="__main__":
    q,output=map(Path,sys.argv[1:])
    assert sha256(q.read_bytes()).hexdigest()==MODEL_SHA
    output.mkdir(parents=True,exist_ok=True)
    make(output/"figure-01-workflow.pdf")
    (output/"figure-01-workflow-data.json").write_text(json.dumps({"q_sha256":MODEL_SHA,
        "training_questions":70,"repeated_completions_per_eligible_action":4,"head_count":5,
        "actions":["STOP","CONTINUE","VERIFY","RESTART"],"cost_per_1024_generated_tokens":.10,
        "figure_type":"Architecture schematic. No accuracy result or claim of model fine-tuning."},indent=2)+"\n")
