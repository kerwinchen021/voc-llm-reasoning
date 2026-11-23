"""Apply the source-frozen conservative read to the already exposed 175-case transfer."""
from fractions import Fraction
from pathlib import Path
import fcntl
import json
import sys
from time import perf_counter
import numpy as np
import portable_voc
from audit_mathqa_paid_state_budget import features,state_features
from collect_sciq_word_reviews import register,bind
from fit_stop_tail_value import predict
from freeze_margin_stop import report
from measure_native_budget_split import CUE
from measure_native_tail_budget import at_cap
from measure_prefix_calculation import study_dir
from measure_stop_release import SEEDS,mention,raw_rows
from mmlupro_blind_fusion_live import scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from voc_baseline.grading import grade_answer,extract_answer
from stochastic_voc import mathqa_validation_extension_online as legacy


def run(root):
    p=study_dir(root);e=p/'mixed-budget/extra-source/expression-adapter';old=e/'reserved-transfer';prev=e/'stop-release/value/conservative'
    out=prev/'transfer175';out.mkdir(exist_ok=True);a=read(old/'AUDIT.json');f=read(prev/'FROZEN.json');m=read(prev.parent/'FROZEN.json')
    assert f['model']==hash_file(prev.parent/'FROZEN.json')
    seal=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),reference=hash_file(old/'AUDIT.json'),rule=hash_file(prev/'FROZEN.json'),
        scope='Already exposed 175, no refit or outcome-based adjustment. Exact original seed/state/action, on eligible STOP inspect only first 192 additional answer tokens. If complete or offered box use it; else compute frozen low-loss decision using observed text only and skip 512 when below source cut. Pay an actual new 192 read and neutral on purchased cases; charge prior two lookups, all native calls, no new neural score on a policy skip. Reuse frozen full bills and verify old totals. Development replay, no whole policy time.'))
    data={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    reg=read(old/'FROZEN.json');ids=reg['hard']+reg['cheap'];raw=raw_rows(ids)
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _,_,plan,_=bind(root);b,_,_=v60.gate.backend_for(REG,plan);receipts={};seeds={};counts={};timings={}
    for s in SEEDS:
        rows={};timings[s]=0.;counts[s]={}
        for name,h in a['receipts'].items():
            if not name.startswith(str(s)):continue
            src=old/name;assert hash_file(src)==h;batch=read(src)['rows'];path=out/name
            if not path.exists():
                tick=perf_counter();z={}
                for k,v in batch.items():
                    tri=v['candidate'];why='other';details={};q=data[k];ref=raw[k,s]
                    if v.get('action')=='STOP':
                        ids0=ref['raw']['answer']['token_ids'];tail=b.tokenizer.decode(ids0[:192],skip_special_tokens=True)
                        opts=q['question'].rsplit(' Answer choices are ',1)[1].removesuffix('. Give the numerical value.').split(', ')
                        closed=False
                        if r'\boxed{' in tail and '}' in tail.rsplit(r'\boxed{',1)[1]:
                            try:closed=Fraction(str(extract_answer(tail)).replace(',','')) in map(Fraction,opts)
                            except (ValueError,ZeroDivisionError):pass
                        if len(ids0)<=192 or closed:why='native_finished'
                        else:
                            ev=mention(tail,opts) or {};xx=features(q['question'],False)+state_features(ref['original_state']['text'],'STOP',opts)+state_features(tail,'STOP',opts)+[int(ev.get(v,False)) for v in ('recent','repeated','terminal')]
                            y=predict(m['model'],np.array([xx]))[0,0];density=float(y[0]/max(.03125,y[1]))
                            why='shorten' if density<=f['cut'] else 'retain512';details=dict(density=density)
                        if why in ('shorten','native_finished'):
                            t=at_cap(b,ref,192,opts);text=t['text'];g=t['gen'];total=t['total']+2*len(b.encode(q['question']))
                            if t['read']:
                                seq=[b.encode(o+'}') for o in opts];ctx=b.encode(CUE);prior=scorer_for(b)(b,ctx,seq);r=t['read'];pick=int(np.argmax(np.array(r['scores'])-.5*np.array(prior)))
                                diff=len(seq[pick])-r['generated'];g+=diff;total+=diff+len(ctx)+len(opts)*(max(map(len,seq))-1);text=r'\boxed{'+opts[pick]+'}'
                                details.update(scores=r['scores'],prior=list(map(float,prior)),choice=pick)
                            tri=[int(grade_answer(text,q['answer'],q['grader']).correct),g,total];details['text']=text
                    z[k]=dict(route=why,metrics=tri,original=v['original'],incumbent=v['candidate'],**details)
                atomic(path,dict(registration=seal,rows=z,component_seconds=perf_counter()-tick))
            d=read(path);assert d['registration']==seal and set(d['rows'])==set(batch);receipts[name]=hash_file(path);rows.update(d['rows']);timings[s]+=d['component_seconds']
        assert set(rows)==set(ids)
        for v in rows.values():counts[s][v['route']]=counts[s].get(v['route'],0)+1
        seeds[s]=rows
    arrays={k:np.array([[seeds[s][i][k] for i in ids] for s in SEEDS]) for k in ('metrics','original','incumbent')}
    assert arrays['incumbent'].sum(axis=1).tolist()==a['scopes']['combined']['totals'] and arrays['original'].sum(axis=1).tolist()==a['scopes']['combined']['reference']
    results=report(arrays['metrics'],arrays['original'])
    atomic(out/'AUDIT.json',dict(registration=seal,seeds=SEEDS,result=results,counts=counts,receipts=receipts,component_seconds=timings))
    print(results['totals'],counts)


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    with (root/'short-option-rotation-development/worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);run(root)
