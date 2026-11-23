"""Compare the verifier's frozen accept/reject decisions with equal-count, cost-matched random routing."""
import json
from pathlib import Path
import sys
import numpy as np
from transformers import AutoTokenizer
from collect_sciq_word_reviews import register
from evaluate_rotated_option_adapter import incumbent,policy
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy


def run(root):
    p=study_dir(root);e=p/'mixed-budget/extra-source/expression-adapter';out=e/'option-adapter/verifier/evaluation'
    audited=read(out/'AUDIT.json');fixed=read(out/'FROZEN.json')
    reg=register(out/'RANDOM_REGISTRATION.json',dict(code=hash_file(Path(__file__)),policy=hash_file(out/'AUDIT.json'),
        replications=30000,seed=104093,scope='Post-freeze comparison on each reported exposed group. Keep both earlier symbolic policies and all paid verifier probes. '
        'Replace only the numerical acceptance rule by a uniform random subset of the same size, shared across both seeds. All terminal emissions and actual fallback work are item-specific. '
        'Retain draws only when generation and full submitted + generation are each within +/-2.5% of candidate in both seeds. Report conditional counts and joint accuracy; diagnostic Monte Carlo, no policy selection.'))
    tok=AutoTokenizer.from_pretrained(str(MODEL.parent),local_files_only=True)
    bank={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    results={}
    for panel,observed in audited['panels'].items():
        ids,base,ref,eligible=incumbent(root,p,e,bank,panel);rows={}
        for name,h in audited['receipts'].items():
            if name.startswith(panel+'-'):
                f=out/name;assert hash_file(f)==h;rows.update(read(f)['rows'])
        assert set(rows)==eligible
        # Force rejection or acceptance only after physically paying exactly the same probe.
        rejected,_=policy(ids,base,ref,rows,bank,tok,float('inf'))
        forced,_=policy(ids,base,ref,rows,bank,tok,-float('inf'))
        actual,actions=policy(ids,base,ref,rows,bank,tok,fixed['cut']);target=actual.sum(axis=1)
        assert target.tolist()==observed['result']['totals']
        inc=(forced-rejected)[:,[i for i,k in enumerate(ids) if k in eligible]]
        start=rejected.sum(axis=1);n=len(eligible);b=actions['accepted'];rng=np.random.default_rng(104093)
        matches=[]
        for _ in range(60):
            order=np.argpartition(rng.random((500,n)),b-1,axis=1)[:,:b]
            z=start[:,None]+inc[:,order].sum(axis=2)
            keep=np.all(np.abs(z[:,:,1:]/target[:,None,1:]-1)<=.025,axis=(0,2))
            matches.extend(z[:,keep].transpose(1,0,2).tolist())
        a=np.array(matches)
        results[panel]=dict(n=len(ids),eligible=n,adopted=b,observed=target.tolist(),matching=len(a),draws=30000,
            mean_totals=a.mean(axis=0).tolist() if len(a) else None,
            interval_correct=np.quantile(a[:,:,0],[.025,.975],axis=0).T.tolist() if len(a) else None,
            probability_at_least_both=float(np.all(a[:,:,0]>=target[:,0],axis=1).mean()) if len(a) else None)
    atomic(out/'MATCHED_RANDOM.json',dict(registration=reg,panels=results))
    print({k:(v['matching'],np.array(v['mean_totals'])[:,0].tolist(),v['probability_at_least_both']) for k,v in results.items()})


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
