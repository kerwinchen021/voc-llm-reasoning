"""Rebuild science branch costs and accuracy from the frozen execution receipts."""
from collections import Counter
from pathlib import Path
import json
import sys
import numpy as np
from collect_sciq_word_reviews import bind
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_resume16_transfer import panels
from voc_baseline.grading import grade_answer


def run(root):
    e=study_dir(root)/'mixed-budget/extra-source/expression-adapter';out=e/'science-transfer';a=read(out/'AUDIT.json');ref=panels(root,bind(root)[0]);by={}
    for name,h in a['receipts'].items():
        f=out/name;assert hash_file(f)==h;panel,qs,prior,_,_=ref[name];batch=read(f);seed=str(batch['seed']);z=by.setdefault(panel,{}).setdefault(seed,Counter())
        for q,pr in zip(qs,prior,strict=True):
            k=q['id'];item=a['rows'][panel][k][seed];base=batch['arms']['original']['rows'][k];cand=batch['arms']['candidate']['rows'][k]
            for key,row in [('original',base),('candidate',cand)]:
                calls=row['calls'];g=sum(v[1] for v in calls);t=sum(v[0]+v[1] for v in calls)
                acc=int(grade_answer(row['text'],q['answer'],q['grader']).correct);assert item[key]==[acc,g,t]
                for field,value in zip(('correct','generated','total'),(acc,g,t),strict=True):z[key+'_'+field]+=value
            if cand['route']=='native':
                # Two CPU queries precede the 256-token checkpoint.
                assert cand['calls'][0][1]==cand['calls'][1][1]==0
                used=cand['calls'][2][1];assert 0<used<=256;z['checkpoint']+=used
                z['after_checkpoint']+=item['candidate'][1]-used
                z['native']+=1
                z['checkpoint_input']+=cand['calls'][2][0];z['symbolic_query_inputs']+=sum(v[0] for v in cand['calls'][:2])
            else:z['direct']+=1;z['direct_emit']+=item['candidate'][1]
            z['n']+=1;z['original_vs_archive_correct_match']+=int(item['original'][0]==grade_answer((pr['raw'].get('answer') or {}).get('text',''),q['answer'],q['grader']).correct)
        for arm,r in batch['arms'].items():z[arm+'_seconds']+=r['seconds']
    for panel,sy in by.items():
        for j,s in enumerate(a['seeds']):
            z=sy[str(s)];r=a['panels'][panel];assert z['n']==r['n']
            for key,field in [('original','reference'),('candidate','totals')]:
                assert [z[key+'_'+t] for t in ('correct','generated','total')]==r['paired'][field][j]
                assert abs(z[key+'_seconds']-r['elapsed'][str(s)][key])<1e-7
            z['prefix_floor_gen']=z['checkpoint']+z['direct_emit']
            z['remaining_gen_at_half_budget']=z['original_generated']//2-z['prefix_floor_gen']
            assert z['candidate_generated']==z['prefix_floor_gen']+z['after_checkpoint']
    atomic(out/'RECONCILED.json',dict(audit=hash_file(out/'AUDIT.json'),by_panel=by,
        scope='Whole-policy regrade and per-branch generation. Prefix floor holds observed routing and observed original checkpoint lengths fixed and grants a free terminal, so it is only a lower bound on this candidate. Positive remaining budget is the maximum terminal allowance before exceeding half of matched Original70 generation.'))
    print({p:{s:(v['n'],v['remaining_gen_at_half_budget']) for s,v in a.items()} for p,a in by.items()})


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
