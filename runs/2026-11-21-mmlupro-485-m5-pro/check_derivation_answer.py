"""Audit direct commitments in the actual drafts before rerunning a numeric readout."""
from collections import Counter
from pathlib import Path
import re
import sys

from tokenizers import Tokenizer
from audit_option_trajectory import NUMBER, parsed
from measure_stream_review import ROOT, STUDY, batches
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL, hash_file
from voc_baseline.grading import grade_answer

CUE=re.compile(r"(?:\\boxed\s*\{|(?:answer|result|value)(?:\s+(?:is|of|would be|should be))?\s*[:=]?\s*|(?:therefore|thus|hence)[,:]?\s*(?:(?:it is|we get|there are)\s*)?|=\s*)$",re.I)


def commitment(text,completed):
    text=text.replace("**","").replace("$","").replace("\\(","").replace("\\)","")
    declared=[]
    for m in NUMBER.finditer(text):
        if not completed and (m.end()==len(text) or text[m.end():] in (".","/",",")):
            continue
        if CUE.search(text[max(0,m.start()-56):m.start()]):
            declared.append((m.start(),m.group()))
    return declared[-1][1] if declared else None


def run(root):
    out=root/ROOT/STUDY/"menu-visibility"
    audit=read(out/"AUDIT.json");qs={};orig={}
    for _,(_,items,controls,_,_) in batches(root,"source"):
        for q,c in zip(items,controls,strict=True):
            qs[q["id"]]=q;orig[q["id"],c["seed"]]=c
    tok=Tokenizer.from_file(str(MODEL.with_name("tokenizer.json")))
    summary={};rows=[]
    for n,h in audit["receipts"].items():
        receipt=checked_batch(out/n,h)
        for a,arm in receipt["arms"].items():
            for z in arm["rows"]:
                k=z["id"];q=qs[k];seed=z["seed"];c=orig[k,seed]
                vals=options(q["question"]); nums=list(map(parsed,vals))
                signal=commitment(z["draft"],z["finish"]=="eos")
                v=parsed(signal) if signal is not None else None
                i=nums.index(v) if v in nums else None
                ro=z["readout"]; old=ro["choice"]
                correct=lambda j:int(grade_answer(r"\boxed{"+vals[j]+"}",q["answer"],q["grader"]).correct)
                emit=len(tok.encode(r"\boxed{"+vals[i]+"}",add_special_tokens=False).ids) if i is not None else 0
                chosen=old if i is None else i;g=z["gen"] if i is None else len(z["kept"])+emit
                total=z["total"] if i is None else g+z["submitted"]
                control=c["output_tokens"]
                retry_gen=len(z["kept"])+control if i is None else g
                retry_total=retry_gen+z["submitted"]+c["input_tokens_submitted"] if i is None else total
                t=summary.setdefault(a,{}).setdefault(str(seed),Counter())
                t.update(n=1,source_readout=correct(old),parsed=correct(chosen),original=int(c["correct"]),
                    accepted=int(i is not None),accepted_correct=correct(i) if i is not None else 0,
                    different=int(chosen!=old),gen=g,total=total,base_gen=control,base_total=control+c["input_tokens_submitted"],
                    retry_correct=int(c["correct"]) if i is None else correct(i), retry_gen=retry_gen,retry_total=retry_total)
                rows.append(dict(id=k,seed=seed,arm=a,claim=signal,choice=i,readout=old,hit=correct(chosen),gen=g,total=total))
    atomic(out/"DIRECT_COMMITMENT.json",dict(independent=False,training_only=True,audit=hash_file(out/"AUDIT.json"),
        runner=hash_file(Path(__file__)),summary=summary,rows=rows,
        scope="Exploratory on same pilot. A literal explicit numeric claim that exactly matches an offered value bypasses paid numeric readout. Otherwise retain that readout, or compare full Original70 restart inclusive of draft. Canonical boxed output charged. No separate timing."))
    print(summary)

if __name__=="__main__":run(Path(sys.argv[1]).resolve())
