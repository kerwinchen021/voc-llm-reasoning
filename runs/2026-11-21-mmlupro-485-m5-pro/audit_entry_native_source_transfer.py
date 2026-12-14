"""Check the prompt-only utility predictor on each held-out historical source."""
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr
from tokenizers import Tokenizer

from fit_entry_native_transfer import NAME, fit_predict, load
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
import portable_voc


def run(root):
    out=root/NAME
    registration=out/"REGISTRATION.json"; spec=read(registration)
    tok=Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    panels={};sources={}
    for k in ("477","485"):
        panels[k],deps=load(root,k,tok);sources.update(deps)
    assert sources==spec["source_sha256"]
    result={}
    for target,train in (("477","485"),("485","477")):
        rows,labels=zip(*panels[target],strict=True)
        labels=np.stack(labels)
        actual=labels[:,0]-.1*labels[:,1]/1024
        scores=fit_predict(panels[train],rows)
        assert scores.shape==actual.shape
        order=np.argsort(scores,kind="stable")
        subsets={name:idx for name,idx in zip(("low","middle","high"),np.array_split(order,3),strict=True)}
        subsets["above_zero"]=np.flatnonzero(scores>0)
        result[target]=dict(n=len(rows),rank_correlation=float(spearmanr(actual,scores).statistic),
            mean_predicted=float(scores.mean()),mean_observed=float(actual.mean()),
            score_groups={name:dict(n=len(idx),mean_predicted=float(scores[idx].mean()),
                mean_observed=float(actual[idx].mean()),mean_correctness_gain=float(labels[idx,0].mean()),
                mean_additional_generated=float(labels[idx,1].mean())) for name,idx in subsets.items() if len(idx)})
    atomic(out/"SOURCE_TRANSFER.json",dict(independent=False,by_held_source=result,
        registration_sha256=portable_voc.hash_file(registration),runner_sha256=portable_voc.hash_file(Path(__file__)),
        scope="One record per question, averaged over the two seeds. Opposite-source training only. Tertiles describe ranking over all historical questions; no validation on the independent reserve."))
    print([(k,v['rank_correlation'],v['score_groups']['low']['mean_correctness_gain'],v['score_groups']['high']['mean_correctness_gain']) for k,v in result.items()])


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
