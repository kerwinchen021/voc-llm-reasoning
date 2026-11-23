"""Clarify the approved-style paired-learning diagram without redrawing its mechanics."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys

from pypdf import PdfReader, PdfWriter
from pypdf.generic import TextStringObject
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas


ORIGINAL_SHA="0c6320cf9d92e82942a69798ee7aba3ece4cbc7068ff30a58d9dd88a03162bf6"
CHANGES=(
    (425.25,170.746924,"Gain","Net gain","#147d75"),
    (425.25,151.687039,"Full cost","Full output cost","#a86e32"),
    (376.696875,57.517451,"Outcome barrier","Decision boundary","#5d7083"),
)


def replace_labels(source,target):
    assert sha256(source.read_bytes()).hexdigest()==ORIGINAL_SHA
    reader=PdfReader(source)
    assert len(reader.pages)==1
    writer=PdfWriter()
    page=writer.add_page(reader.pages[0])
    source_ops=page.get_contents()
    changes=[]
    for x,y,old,new,color in CHANGES:
        matches=[i for i,(args,op) in enumerate(source_ops.operations) if op==b"cm" and len(args)==6
                 and abs(args[4]-x)<.00001 and abs(args[5]-y)<.00001]
        assert len(matches)==1,(old,matches)
        i=matches[0]
        snippet=source_ops.operations[i+1:i+7]
        instructions=[j for j,(args,op) in enumerate(snippet) if op==b"TJ"]
        assert len(instructions)==1,(old,snippet)
        original=snippet[instructions[0]][0][0]
        assert "".join(x for x in original if isinstance(x,TextStringObject))==old
        changes.append(i+1+instructions[0])
    source_ops.operations=[pair for i,pair in enumerate(source_ops.operations) if i not in changes]
    page.replace_contents(source_ops)
    overlay=BytesIO()
    canvas=Canvas(overlay,pagesize=(float(page.mediabox.width),float(page.mediabox.height)),invariant=True)
    for x,y,_,new,color in CHANGES:
        canvas.setFillColor(HexColor(color))
        canvas.setFont("Helvetica",6.75)
        canvas.drawString(x,y,new)
    canvas.showPage()
    canvas.save()
    overlay.seek(0)
    page.merge_page(PdfReader(overlay).pages[0])
    writer.add_metadata({"/Title":"Paired learning and frozen evaluation with clarified labels"})
    target.parent.mkdir(exist_ok=True,parents=True)
    with target.open("wb") as handle:
        writer.write(handle)
    checked=PdfReader(target).pages[0]
    assert list(checked.mediabox)==list(reader.pages[0].mediabox)
    text=checked.extract_text()
    for label in ("CAP 256","CAP 384","Rescue","Spoil","Freeze policy",*(new for _,_,_,new,_ in CHANGES)):
        assert label in text,label


if __name__=="__main__":
    replace_labels(*(Path(x) for x in sys.argv[1:]))
