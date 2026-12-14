"""Reconcile both source seeds, paired uncertainty and the minimum shared switches from cap 448."""
import json
from pathlib import Path
import sys
import numpy as np
from audit_range_fallback import solve
from collect_sciq_word_reviews import register
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file


def run(root):
    p=study_dir(root)/'mixed-budget/margin'
    index=Path(__file__).resolve().parents[2]/'research-site-handoff/voc/assets/replays/mixed-budget/index.html'
    reg=register(p/'PAIR_REGISTRATION.json',dict(code=hash_file(Path(__file__)),source=hash_file(p/'SOURCE.json'),
        replay=hash_file(index),scope='Pair fixed cap384,416,448 with Original70 for each of the 351 source questions and seeds. Resample the question index with replacement 12000 times. Check if a shared subset can be shortened from 448 to 384 or 416 to meet both seed targets; this post-hoc optimization knows outcomes. No IDs exported for fitting.'))
    data=json.loads(index.read_text().split('<script type="application/json" id="data">',1)[1].split('</script>',1)[0])
    assert data['receipt']==hash_file(p/'SOURCE.json')
    ids=data['items'];n=len(ids);seeds=data['seeds']
    metrics={};comparisons={};ix=np.random.default_rng(103313).integers(n,size=(12000,n))
    for c in ('original','384','416','448'):
        m=np.array([[row['seeds'][str(s)]['original'] if c=='original' else row['seeds'][str(s)]['caps'][c]['value']
            for row in ids] for s in seeds]);metrics[c]=m
        assert m.sum(axis=1).tolist()==data['totals'][c]
        if c=='original':continue
        v=[]
        for a,b in zip(m,metrics['original'],strict=True):
            delta=a[:,0]-b[:,0];ca=a[ix].sum(axis=1);cb=b[ix].sum(axis=1)
            bounds=np.quantile(np.c_[100*(ca[:,0]-cb[:,0])/n,100*(1-ca[:,1:]/cb[:,1:])],[.025,.975],axis=0)
            v.append(dict(wins=int((delta>0).sum()),losses=int((delta<0).sum()),
                accuracy_delta_pp=100*delta.mean(),savings_pct=(100*(1-a[:,1:].sum(axis=0)/b[:,1:].sum(axis=0))).tolist(),
                interval95=bounds.T.tolist()))
        comparisons[c]=v
    base=metrics['original'].sum(axis=1)
    # The helper minimizes count and then generation; unchanged trusted rows can never help.
    hindsight={c:solve(metrics['448'],metrics[c],base,base[:,0]+1) for c in ('384','416')}
    out=dict(registration=reg,source_only=True,seeds=seeds,questions=n,comparisons=comparisons,
             shared_choice_from_448=hindsight)
    atomic(p/'PAIRED.json',out);print(comparisons['448'],hindsight)


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
