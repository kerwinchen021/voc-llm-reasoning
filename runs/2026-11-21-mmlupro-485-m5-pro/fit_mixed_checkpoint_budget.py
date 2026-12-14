"""Learn whether to spend the remaining mixed-cohort budget after 384 native tokens."""
import json
from pathlib import Path
import re
import sys
import numpy as np
from tokenizers import Tokenizer
from audit_archived_prefix_allocation import groups,train_score
from audit_checkpoint_numeric_evidence import evidence
from collect_sciq_word_reviews import register
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy
from fractions import Fraction

CAPS=('384','416','448','original')


def run(root):
    p=study_dir(root);mixed=p/'mixed-budget';out=mixed/'margin'
    site=Path(__file__).resolve().parents[2]/'research-site-handoff/voc/assets/replays/mixed-budget/index.html'
    ledger=read(p/'native-tail/AUDIT.json')
    reg=register(out/'CHECKPOINT_REGISTRATION.json',dict(code=hash_file(Path(__file__)),mixed=hash_file(mixed/'SOURCE.json'),
        frontier=hash_file(out/'SOURCE.json'),replay=hash_file(site),caps=list(CAPS),
        scope='Five question-family folds within the two source strata. Always end on an already complete native answer or offered box at 384. Otherwise estimate gain of 416/448/full vs stopping using only current native phase, original Q action, numeric mentions and conclusion cues in observed text. Compare side-effect-free CPU features to adding all five actually paid likelihood scores. Closed/accepted symbolic outcomes fixed. Use group-bootstrap ridge and select lambda on training folds at 49% generation and total<=Original70, evaluate once on each held fold. Charge every discarded query and output. Exclude all reserved readouts.'))
    payload=json.loads(site.read_text().split('<script type="application/json" id="data">',1)[1].split('</script>',1)[0])
    assert payload['receipt']==hash_file(out/'SOURCE.json')
    rows=payload['items'];seeds=payload['seeds'];ids=[q['id'] for q in rows];n=len(rows)
    trusted=np.array([q['trusted'] for q in rows]);cheap=np.zeros((2,n),bool)
    values=np.zeros((4,2,n,3),int);orig=np.zeros((2,n,3),int);probe=np.zeros((2,n,2),int);x=[];extra=[]
    tok=Tokenizer.from_file(str(MODEL.with_name('tokenizer.json')))
    data={q['id']:q for q in rows}
    fold=np.zeros(n,int)
    for mask in (trusted,~trusted):
        _,fold[mask]=groups([k for k,b in zip(ids,mask,strict=True) if b],data)
    for j,seed in enumerate(seeds):
        observed={}
        for off in range(0,(~trusted).sum(),8):
            path=p/'native-tail'/f'{off//8:02d}-{seed}.json';assert hash_file(path)==ledger['receipts'][path.name]
            observed.update(read(path)['rows'])
        for i,q in enumerate(rows):
            r=q['seeds'][str(seed)];orig[j,i]=r['original']
            for a,c in enumerate(CAPS[:-1]):values[a,j,i]=r['caps'][c]['value']
            if q['trusted']:
                values[-1,j,i]=values[0,j,i];continue
            query=len(tok.encode(q['question'],add_special_tokens=False).ids)
            values[-1,j,i]=orig[j,i]+[0,0,query]
            state=r['caps']['384']
            ro=observed[q['id']]['384']['read']
            if ro is None:continue
            cheap[j,i]=True
            stem,menu=q['question'].rsplit(' Answer choices are ',1)
            options=list(map(Fraction,menu.removesuffix('. Give the numerical value.').split(', ')))
            partial=state['intervention']+'\n'+state['answer_prefix']
            ev=evidence(partial,stem,options)
            x.append([*(r['action']==a for a in ('STOP','CONTINUE','VERIFY','RESTART')),
                      state['phase']=='answer',len(state['answer_prefix'])/1024,len(partial)/2048,
                      np.log1p(partial.count('=')),np.log1p(partial.count('\n')),
                      bool(re.search(r'\b(therefore|thus|the answer is)\b',partial,re.I)),
                      *ev[:,:6].max(axis=0),*ev[:,:6].mean(axis=0)])
            scores=np.sort(ro['scores']);extra.append([scores[-1],scores[-1]-scores[-2],scores[-1]-scores[0]])
            probe[j,i]=[ro['generated'],ro['submitted']+ro['generated']]
    where=np.where(cheap);jf,ii=where;fopen=fold[ii];res={}
    for paid in (False,True):
        options=values.copy()
        if paid:options[1:,:,:,1:]+=probe[None]
        xs=np.c_[x,extra] if paid else np.array(x)
        yy=(options[:,jf,ii]-options[0,jf,ii]).transpose(1,0,2).astype(float)
        yy[:,:,1:]/=1024
        actual=values[0].copy();selected=np.zeros(len(ii),int);prices=[]
        for f in range(5):
            tr=fopen!=f;te=~tr;mask=fold!=f
            model=train_score(xs[tr],yy[tr].reshape(tr.sum(),-1),ii[tr])
            pred=model(xs).reshape(len(xs),len(CAPS),3)
            best=None
            for price in (0,.025,.05,.075,.1,.15,.2,.3,.4,.6,.8,1.,1.5,2.,3.,5.,10.,100.):
                a=(pred[:,:,0]-price*pred[:,:,1]).argmax(axis=1)
                tryout=values[0].copy();tryout[jf,ii]=options[a,jf,ii]
                b=tryout[:,mask].sum(axis=1);o=orig[:,mask].sum(axis=1)
                over=max(0,(b[:,1]/(.49*o[:,1])).max()-1,(b[:,2]/o[:,2]).max()-1)
                rank=(over,-min(b[:,0]-o[:,0]),-sum(b[:,0]),sum(b[:,1]))
                if best is None or rank<best[0]:best=rank,price,a
            selected[te]=best[2][te];prices.append(best[1])
        actual[jf,ii]=options[selected,jf,ii];a=actual.sum(axis=1);b=orig.sum(axis=1)
        res['paid' if paid else 'native_only']=dict(totals=a.tolist(),prices=prices,open_choices=np.bincount(selected,minlength=4).tolist(),
            pass_both=bool(np.all(a[:,0]>b[:,0]) and np.all(2*a[:,1]<=b[:,1]) and np.all(a[:,2]<=b[:,2])))
    atomic(out/'CHECKPOINT.json',dict(registration=reg,source_only=True,seeds=seeds,n=n,open_by_seed=cheap.sum(axis=1).tolist(),results=res))
    print(res)


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
