"""Regrade live text, compare per-question component estimates, and re-sum batch walls."""
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
from mmlupro_blind_option_vectors import atomic
from portable_voc import hash_file
from voc_baseline.grading import grade_answer
from stochastic_voc import mathqa_validation_extension_online as legacy


def read(p):
    return json.loads(p.read_text())


def run(root):
    exp,=(p.parent for p in root.rglob('expression-adapter/TRAINED.json'));pilot=exp/'reserved-transfer/live16';audit=read(pilot/'AUDIT.json')
    roster={v['id']:v for v in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    html=root.parents[1]/'research-site-handoff/voc/assets/replays/reserved-numeric/index.html'
    archive={v['id']:v for v in json.loads(html.read_text().split('<script id="data" type="application/json">')[1].split('</script>')[0])};by={};detail={}
    for name,h in audit['receipts'].items():
        f=pilot/name;assert hash_file(f)==h;d=read(f);s,i,a=f.stem.split('-');bucket=by.setdefault(s,{}).setdefault(a,Counter());bucket['seconds']+=d['seconds']
        for k,r in d['rows'].items():
            q=roster[k];r0=archive[k]['seeds'][s];ref=r0['candidate' if a=='candidate' else 'original'];out=r['text']
            correct=int(grade_answer(out,q['answer'],q['grader']).correct);assert correct==r['correct']
            total=sum(t+g for t,g in r['calls']);gen=sum(g for t,g in r['calls'])
            if a=='original':
                raw=r['raw'];core=raw['raw'];assert len(raw['original_state']['reasoning'])+sum(len((core.get(x) or {}).get('token_ids',[])) for x in ('answer','continuation'))==gen
            x=[correct,gen,total];match=r['route']==r0['route'] if a=='candidate' else True
            for j,v in zip(('n','correct','gen','total','route_match','all_metrics_match','replay_correct','replay_gen','replay_total'),(1,*x,int(match),int(x==ref),*ref),strict=True):bucket[j]+=v
            detail.setdefault(s,{}).setdefault(k,{})[a]=dict(actual=x,replay=ref,route=r['route'],route_match=match,phase=r.get('phase'))
    for s,arms in by.items():
        for a,b in arms.items():
            target=audit['seeds'][s][a];assert [b[k] for k in ('correct','gen','total')]==target[:3] and abs(target[3]-b['seconds'])<1e-8 and b['n']==16
    rng=np.random.default_rng(103313);resample=rng.integers(0,16,(12000,16));comparison={}
    for seed,records in detail.items():
        arrays={a:np.array([r[a]['actual'] for r in records.values()]) for a in ('candidate','original')}
        c=arrays['candidate'][resample].sum(axis=1);o=arrays['original'][resample].sum(axis=1)
        draws=np.column_stack((100*(c[:,0]-o[:,0])/16,100*(1-c[:,1:]/o[:,1:])))
        comparison[seed]=dict(paired95_by_question=np.quantile(draws,[.025,.975],axis=0).T.tolist(),
            fields=['accuracy difference in pp','generation saving percent','total saving percent'],
            scope='16 development questions. Resample paired questions conditional on these two batches. No wall interval with only two batches.',
            replay_cost_wape={a:(np.abs(np.array([r[a]['replay'] for r in records.values()])-v).sum(axis=0)[1:]/v.sum(axis=0)[1:]).tolist() for a,v in arrays.items()})
    atomic(pilot/'RECONCILED.json',dict(comparison=comparison,audit=hash_file(pilot/'AUDIT.json'),replay=hash_file(html),seeds=by,rows=detail))
    print(by)


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
