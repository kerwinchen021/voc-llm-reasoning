"""Use the observed Original70 action to allocate calibrated native token ceilings."""
from itertools import product
import json
from pathlib import Path
import sys
import numpy as np
from collect_sciq_word_reviews import register
from fit_consecutive_numeric_reads import load_panel
from freeze_margin_stop import report
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy


def run(root):
    p=study_dir(root);prior=p/'mixed-budget/extra-source/expression-adapter/prior';out=prior/'action';out.mkdir(exist_ok=True)
    caps=[384,448,480,512];configs=list(product(caps,caps))
    pre=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),bias=hash_file(prior/'FROZEN.json'),configs=configs,
        scope='Fix source-selected neutral correction, choose one budget for native Original70 STOP and one for other actions once the original checkpoint/Q was already purchased. Source only robust selection: upper 85% paired block-bootstrap cost ratio under half, highest worst-seed lower 15% accuracy gain among feasible. Blocks formed in roster order, 1200 deterministic common draws. Freeze source winner; disclose all conditions on both exposed development panels; neither source nor transfer is independent.'))
    bank={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    result={};weight=read(prior/'FROZEN.json')['choice'][1];assert weight==.5
    for panel in ('source','transfer'):
        ids,values,scores,opens,spent,lengths,correct,ref=load_panel(root,p,panel,bank);wanted=set(ids)
        actions={};lookup={}
        for name,h in read(legacy.OUTPUT/'AUDIT.json')['batch_hashes'].items():
            f=Path(name);assert hash_file(f)==h
            for row in read(f)['arms']['original70']['rows']:
                k=row['problem_id']
                if k in wanted:actions[k,row['seed']]=row['raw']['action']
        for name,h in read(prior/'AUDIT.json')['panels'][panel]['receipts'].items():
            f=prior/name;assert hash_file(f)==h;lookup.update(read(f)['rows'])
        stop=np.array([[actions[k,s]=='STOP' for k in ids] for s in (101971,101977)])
        for ci in range(len(caps)):
            for j,i in zip(*np.where(opens[ci]),strict=True):
                old=scores[ci,j,i].argmax();r=lookup[ids[i]]
                new=(scores[ci,j,i]-weight*np.array(r['score'])).argmax()
                diff=lengths[i,new]-lengths[i,old];values[ci,j,i]+=[correct[i,new]-correct[i,old],diff,diff+r['submitted']]
        n=len(ids);starts=np.arange(0,n,8);nblocks=len(starts)
        def boot(a):
            blocks=np.add.reduceat(a,starts,axis=1)
            return np.einsum('db,sbf->sdf',multiplicity,blocks,optimize=True)
        draw=np.random.default_rng(103939).multinomial(nblocks,np.ones(nblocks)/nblocks,size=1200);multiplicity=draw
        rb=boot(ref);best=None;rows=[];work=[]
        for idx,(a,b) in enumerate(configs):
            v=np.where(stop[:,:,None],values[caps.index(a)],values[caps.index(b)]);vb=boot(v)
            upper=np.quantile(vb[:,:,1:]/rb[:,:,1:],.85,axis=1)
            diff=np.quantile(vb[:,:,0]-rb[:,:,0],.15,axis=1)
            rank=(max(0,float(np.max(2*upper[:,0]-1)),float(np.max(upper[:,1]-1))),-min(diff),-sum(v[:,:,0].sum(axis=1)),sum(v[:,:,1].sum(axis=1)))
            if best is None or rank<best[0]:best=(rank,idx)
            sums=v.sum(axis=1);orig=ref.sum(axis=1);work.append(v)
            rows.append(dict(totals=sums.tolist(),upper_cost_ratio=upper.tolist(),lower_hit_gain=diff.tolist(),meets=bool(np.all(sums[:,0]>orig[:,0]) and np.all(2*sums[:,1]<=orig[:,1]) and np.all(sums[:,2]<=orig[:,2]))))
        if panel=='source':
            idx=best[1];register(out/'FROZEN.json',dict(registration=pre,choice=configs[idx],weight=weight,index=idx))
        idx=read(out/'FROZEN.json')['index'];result[panel]=dict(grid=rows,selected=report(work[idx],ref))
    joint=[cfg for cfg,x,y in zip(configs,result['source']['grid'],result['transfer']['grid'],strict=True) if x['meets'] and y['meets']]
    atomic(out/'AUDIT.json',dict(registration=pre,frozen=hash_file(out/'FROZEN.json'),configs=configs,joint_development=joint,seeds=[101971,101977],panels=result))
    print(read(out/'FROZEN.json')['choice'],[v['selected']['totals'] for v in result.values()],joint)


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
