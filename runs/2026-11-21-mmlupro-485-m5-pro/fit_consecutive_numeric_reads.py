"""Keep or revise earlier numeric evidence while buying a bounded amount of further native work."""
from fractions import Fraction
import json
from pathlib import Path
import sys
import numpy as np
from tokenizers import Tokenizer
from collect_sciq_word_reviews import register
from freeze_margin_stop import report
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy
from voc_baseline.grading import grade_answer


def load_panel(root,p,panel,bank):
    mix=p/'mixed-budget';extra=mix/'extra-source';adapter=extra/'expression-adapter';ex=adapter/'executable';ext=adapter/'extended'
    sy=read(extra/'REGISTRATION.json')['seeds'];caprows={};ref={};trusted={};traces={}
    for name,h in read(ex/(panel.upper()+'.json'))['receipts'].items():
        f=ex/name;assert hash_file(f)==h;traces.update(read(f)['rows'])
    if panel=='source':
        plan=read(extra/'REGISTRATION.json');ids=plan['hard']+plan['trusted']
        for name,h in read(extra/'SOURCE.json')['receipts'].items():
            f=extra/name;assert hash_file(f)==h;s=int(f.stem.split('-')[-1])
            for k,v in read(f)['rows'].items():
                caprows[k,s]=v['calls'];ref[k,s]=v['actions']['original']
                if not v['calls']:trusted[k,s]=v['actions']['448']
    else:
        ids=read(mix/'REGISTRATION.json')['order'];site=root.parents[1]/'research-site-handoff/voc/assets/replays/mixed-budget/index.html'
        d=json.loads(site.read_text().split('<script type="application/json" id="data">',1)[1].split('</script>',1)[0]);assert d['receipt']==hash_file(mix/'margin/SOURCE.json')
        for q in d['items']:
            for s in sy:
                r=q['seeds'][str(s)];k=q['id'];ref[k,s]=r['original'];caprows[k,s]={}
                if q['trusted']:trusted[k,s]=r['caps']['448']['value']
        for folder,key,src,file in [(p/'native-tail','384',None,'AUDIT'),(mix/'margin','448','actions','SOURCE')]:
            for name,h in read(folder/(file+'.json'))['receipts'].items():
                f=folder/name;assert hash_file(f)==h;s=int(f.stem.split('-')[-1])
                for k,v in read(f)['rows'].items():caprows[k,s][key]=(v[src] if src else v)[key]
    for name,h in read(ext/(panel.upper()+'.json'))['receipts'].items():
        f=ext/name;assert hash_file(f)==h;s=int(f.stem.split('-')[-1])
        for k,v in read(f)['rows'].items():caprows[k,s].update(v)
    n=len(ids);caps=('384','448','480','512');values=np.zeros((4,2,n,3),int);scores=np.zeros((4,2,n,5));opened=np.zeros((4,2,n),bool);spent=np.zeros((4,2,n,2),int)
    tok=Tokenizer.from_file(str(MODEL.with_name('tokenizer.json')))
    lengths=np.zeros((n,5),int);correct=np.zeros((n,5),int);keep=np.zeros(n,bool)
    threshold=read(ex/'FROZEN.json')['threshold']
    for i,k in enumerate(ids):
        q=bank[k];opts=q['question'].rsplit(' Answer choices are ',1)[1].removesuffix('. Give the numerical value.').split(', ')
        lengths[i]=[len(tok.encode(v+'}',add_special_tokens=False).ids) for v in opts];correct[i]=[Fraction(v)==Fraction(q['answer']) for v in opts]
        for j,s in enumerate(sy):
            if (k,s) in trusted:values[:,j,i]=trusted[k,s];continue
            row=traces[k];lookup=row['query'];items=row['candidates']
            if items:
                top=max(items,key=lambda v:v['similarity'])
                if top['similarity']>=threshold:
                    c=top['index'];g=top['length']+row['emit'][c];values[:,j,i]=[correct[i,c],g,g+2*lookup];continue
            keep[i]=True
            for a,c in enumerate(caps):
                v=caprows[k,s][c];values[a,j,i]=[int(grade_answer(v['text'],q['answer'],q['grader']).correct),v['gen'],v['total']+2*lookup]
                if v['read']:
                    r=v['read'];scores[a,j,i]=r['scores'];opened[a,j,i]=True;spent[a,j,i]=[r['generated'],r['generated']+r['submitted']]
    baseline=np.array([[ref[k,s] for k in ids] for s in sy]);return ids,values,scores,opened,spent,lengths,correct,baseline


def policy(dataset,early,later,cut,weight):
    ids,values,scores,opened,spent,lengths,correct,_=dataset
    sa=scores[early];sb=scores[later];sorted_scores=np.sort(sa,axis=-1)
    margin=sorted_scores[:,:,-1]-sorted_scores[:,:,-2]
    more=opened[early]&(margin<cut);both=more&opened[later]
    actual=values[early].copy();actual[more]=values[later][more];actual[:,:,1:]+=spent[early]*more[:,:,None]
    chosen=(weight*sa+(1-weight)*sb).argmax(axis=-1);j,i=np.where(both);c=chosen[j,i]
    # Additional/discarded early read is charged only for advanced states; later return is charged at its exact suffix length.
    cost=lengths[i,c]-spent[later,j,i,0]
    actual[j,i,0]=correct[i,c];actual[j,i,1:]+=cost[:,None]
    return actual,more.sum(axis=1).tolist(),both.sum(axis=1).tolist()


def run(root):
    p=study_dir(root);extra=p/'mixed-budget/extra-source';ext=extra/'expression-adapter/extended';out=ext/'sequential';out.mkdir(exist_ok=True)
    caps=[384,448,480,512]
    reg=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),frontier=hash_file(ext/'AUDIT.json'),
        scope='Fixed trusted and lexical branches. If early native finish/box, return as observed. Otherwise measure numeric option margin. Stop above threshold, below it advance same native stream to second checkpoint; pay original full query and speculative emission regardless. If still open pool early and later normalized numeric log scores in option order. Test three pairs 384→448,448→480,448→512 with weights 0,.25,.5,.75 and margin cut defined by four source-only quantiles (.25,.5,.75,1, plus no continuation). At 1 include all. Pick on 270 under 47% generation and full total constraints. Freeze, then replay prior351. No lag or uncharged lookahead. Record all conditions as development with distinct source-selected result.'))
    bank={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())};configs=[];results={}
    for panel in ('source','transfer'):
        d=load_panel(root,p,panel,bank);b=d[-1].sum(axis=1)
        if panel=='source':
            for a,z in ((0,1),(1,2),(1,3)):
                sorted_scores=np.sort(d[2][a],axis=-1);m=(sorted_scores[:,:,-1]-sorted_scores[:,:,-2])[d[3][a]]
                for cut in [-1,*np.quantile(m,[.25,.5,.75]),1e10]:
                    for weight in (0,.25,.5,.75):
                        configs.append([a,z,float(cut),weight])
        metrics=[];best=None
        for i,(a,z,cut,weight) in enumerate(configs):
            actual,adv,opens=policy(d,a,z,cut,weight);t=actual.sum(axis=1)
            rank=(max(0,(t[:,1]/(.47*b[:,1])).max()-1,(t[:,2]/b[:,2]).max()-1),-min(t[:,0]-b[:,0]),-sum(t[:,0]),sum(t[:,1]))
            metrics.append(dict(totals=t.tolist(),advanced=adv,pooled=opens,pass_both=bool(np.all(t[:,0]>b[:,0]) and np.all(2*t[:,1]<=b[:,1]) and np.all(t[:,2]<=b[:,2]))))
            if best is None or rank<best[0]:best=rank,i
        if panel=='source':
            idx=best[1];frozen=register(out/'FROZEN.json',dict(registration=reg,index=idx,config=configs[idx],caps=caps))
        cfg=read(out/'FROZEN.json');actual,_,_=policy(d,*cfg['config'])
        results[panel]=dict(selected=report(actual,d[-1]),grid=metrics,baseline=b.tolist())
    atomic(out/'AUDIT.json',dict(registration=reg,frozen=frozen,configs=configs,source_only=True,seeds=read(extra/'REGISTRATION.json')['seeds'],panels=results))
    print(cfg,[v['selected']['totals'] for v in results.values()],sum(a['pass_both'] and b['pass_both'] for a,b in zip(results['source']['grid'],results['transfer']['grid'])))


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
