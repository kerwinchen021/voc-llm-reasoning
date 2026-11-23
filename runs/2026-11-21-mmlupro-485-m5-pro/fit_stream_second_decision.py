"""Learn the terminal decision before estimating the value of reaching that decision."""
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
from allocate_stream_budget import allocate
from collect_sciq_word_reviews import register
from fit_stream_review import choose,features,fit,menu,predict,summary
from measure_stream_review import ROOT,STUDY,batches
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file


def dataset(root,role):
    p=root/ROOT/STUDY/role;receipts=read(p/"RECEIPTS.json");rows=[]
    for name,(panel,qs,controls,_,_) in batches(root,role):
        raw=checked_batch(p/name,receipts["batches"][name])["rows"]
        for v,c in zip(qs,controls,strict=True):
            r=raw[v["id"]];a=r["early"];b=r["late"] or a
            z=menu(v,c,r);x2=features(v["question"],r["prompt"],b,r["terminal"])
            stop,later,retry=z["matrix"]
            # At the later time both option reviews have already been paid for.
            # Choosing the earlier content changes only the emitted numeric suffix.
            sunk=later[1:]-b["emit"]
            final=np.array([[stop[0],*(sunk+a["emit"])],later,z["original"]+np.r_[0,sunk]])
            rows.append(dict(z,panel=panel,batch=name,early=a,prompt=r["prompt"],
                        last=dict(z,x=np.r_[z["x"],x2,a["choice"]==b["choice"]],matrix=final)))
    return rows


def late_choices(model,rows,price):
    return choose(predict(model,[r["last"]["x"] for r in rows]),price,[r["terminal"] for r in rows])


def replace_advance(rows,ix):
    result=[]
    for r,a in zip(rows,ix,strict=True):
        m=r["matrix"].copy();m[1]=r["last"]["matrix"][a]
        result.append(dict(r,matrix=m))
    return result


def freeze(root):
    study=root/ROOT/STUDY;rows=dataset(root,"source")
    price=read(study/"FROZEN.json")["price"]
    assert price is not None
    protocol=register(study/"TWO_STAGE_PROTOCOL.json",dict(runner=hash_file(Path(__file__)),source=hash_file(study/"source/RECEIPTS.json"),
        cost=price,scope="Terminal actions are emit early, emit late, restart Original70, paying both reviews. Learn stage two solely on source. Fit the entry Q to out-of-fold realized outcomes of that downstream policy (whole-question splits). Final source-trained stage two is applied on held panels. Keep same price at stage two and exact allocation at stage one; no target outcome used to fit or select settings."))
    folds=np.array([int.from_bytes(sha256(r["id"].encode()).digest()[:4],"big")%5 for r in rows])
    out=np.zeros(len(rows),int)
    for f in range(5):
        tr=[r["last"] for r,j in zip(rows,folds,strict=True) if j!=f]
        test=[r for r,j in zip(rows,folds,strict=True) if j==f]
        out[folds==f]=late_choices(fit(tr),test,price)
    revised=replace_advance(rows,out)
    model=dict(first=fit(revised),last=fit([r["last"] for r in rows]),price=price,protocol=protocol,
               terminal_oof=summary([r["last"] for r in rows],out))
    register(study/"TWO_STAGE_FROZEN.json",model)
    print("conditional terminal action OOF",model["terminal_oof"])


def run(root):
    study=root/ROOT/STUDY;model=read(study/"TWO_STAGE_FROZEN.json");rows=dataset(root,"transfer")
    assert {r["id"] for r in rows}.isdisjoint(read(study/"FROZEN.json")["train_ids"])
    final=late_choices(model["last"],rows,model["price"])
    revised=replace_advance(rows,final);chosen=np.zeros(len(rows),int);details={}
    for batch in dict.fromkeys(r["batch"] for r in rows):
        idx=[i for i,r in enumerate(rows) if r["batch"]==batch];rr=[revised[i] for i in idx]
        a,pred,spend=allocate(model["first"],[r["x"] for r in rr],[r["early"] for r in rr],[r["prompt"] for r in rr],[r["terminal"] for r in rr])
        chosen[idx]=a
        details[batch]=dict(first=a.tolist(),terminal=final[idx].tolist(),ids=[r["id"] for r in rr],**spend)
    panels={}
    for p in sorted(set(r["panel"] for r in rows)):
        ix=[i for i,r in enumerate(rows) if r["panel"]==p]
        selected=[i for i in ix if chosen[i]==1]
        panels[p]=dict(actual=summary([revised[i] for i in ix],chosen[ix]),conditional_late_actions=np.bincount(final[selected],minlength=3).tolist())
    atomic(study/"TWO_STAGE_TRANSFER.json",dict(independent=False,frozen=hash_file(study/"TWO_STAGE_FROZEN.json"),by_panel=panels,batches=details))
    for p,z in panels.items():print(p,[r["actual"] for r in z["actual"].values()],z["conditional_late_actions"])


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    if sys.argv[2]=="source":freeze(root)
    else:run(root)
