"""Paired uncertainty for shifting the same maximum token allowance into the final answer."""
import sys
from pathlib import Path

import numpy as np
from buy_native_answer import ROOT, SEEDS
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file


def run(root):
    parent=root/ROOT/"range-training-mixed/original-pairs/stratified/capped-tail"
    source=parent/"budget-split/AUDIT.json"
    raw=read(source)
    keys=sorted(raw["matrix"])
    matched=read(parent/"FROZEN.json")["pairs"]
    analysis={}
    for group,ids in (("all",keys),("rescue",[p[0] for p in matched]),("stable",[p[1] for p in matched])):
        report={}
        draws=np.random.default_rng(103313).integers(len(ids),size=(20000,len(ids)))
        for new,old in [("64.160","128.96"),("64.224","128.160"),("64.224.box","64.224"),("64.224.explicit","64.224")]:
            arms={}
            for which,key in [("candidate",new),("control",old)]:
                arms[which]=np.array([[raw["matrix"][k][str(seed)][key] for seed in SEEDS] for k in ids])
            a=arms["candidate"]
            b=arms["control"]
            change=a-b
            # Resample entire questions, keeping both seeds and policies together on every draw.
            ac=a[draws].sum(axis=1)
            bc=b[draws].sum(axis=1)
            deltas=np.concatenate(((ac[:,:,:1]-bc[:,:,:1])*100/len(ids),100*(1-ac[:,:,1:]/bc[:,:,1:])),axis=2)
            report[new+" vs "+old]=dict(n=len(ids),candidate=a.sum(axis=0).tolist(),control=b.sum(axis=0).tolist(),
                improved=(change[:,:,0]>0).sum(axis=0).tolist(),harmed=(change[:,:,0]<0).sum(axis=0).tolist(),
                paired95=np.quantile(deltas,[.025,.975],axis=0).transpose(1,2,0).tolist())
        analysis[group]=report
    atomic(parent/"budget-split/PAIRED.json",dict(source=hash_file(source),matched=hash_file(parent/"FROZEN.json"),
        scope="Training questions only. Seed order 103303,103307, metrics correct/generated/total; intervals for accuracy change (percentage points), generated savings (%), total savings (%). Equal maximum reasoning+answer length can have different realized costs. 20,000 paired question resamples retain both seeds. Matched rescue/stable groups were selected by earlier outcomes.",groups=analysis))
    print([(name,r["candidate"],r["control"]) for name,r in analysis["all"].items()])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
