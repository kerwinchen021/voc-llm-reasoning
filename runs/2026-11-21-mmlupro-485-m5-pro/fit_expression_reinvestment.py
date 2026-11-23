"""Use savings from successful arithmetic exits to buy native reasoning where it is predicted to help."""
import json
from pathlib import Path
import sys
import numpy as np
from tokenizers import Tokenizer
from audit_archived_prefix_allocation import groups
from collect_sciq_word_reviews import register
from freeze_margin_stop import dataset,design,allocate,fit,predict,report,PRICES
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy


def panel_inputs(root,p,panel,refs,bank,tok):
    mix=p/'mixed-budget';extra=mix/'extra-source';adapter=extra/'expression-adapter';record=read(adapter/'AUDIT.json')
    sy=read(extra/'REGISTRATION.json')['seeds'];expr={};actions={};raw={}
    for name,h in record['panels'][panel]['receipts'].items():
        f=adapter/panel/'adapted'/name;assert hash_file(f)==h
        s=int(f.stem.split('-')[-1]);expr.update({(k,s):r for k,r in read(f)['rows'].items()})
    if panel=='source':
        plan=read(extra/'REGISTRATION.json');ids=plan['hard']+plan['trusted'];trust=set(plan['trusted'])
        for name,h in read(extra/'SOURCE.json')['receipts'].items():
            f=extra/name;assert hash_file(f)==h
            s=int(f.stem.split('-')[-1])
            for k,v in read(f)['rows'].items():actions[k,s]=v['actions'];raw[k,s]=v['calls'].get('384')
    else:
        plan=read(mix/'REGISTRATION.json');ids=plan['order'];trust=set(plan['cheap'])
        site=root.parents[1]/'research-site-handoff/voc/assets/replays/mixed-budget/index.html'
        payload=json.loads(site.read_text().split('<script type="application/json" id="data">',1)[1].split('</script>',1)[0])
        assert payload['receipt']==hash_file(mix/'margin/SOURCE.json')
        for q in payload['items']:
            k=q['id']
            for s in sy:
                r=q['seeds'][str(s)]
                acts={c:r['caps'][c]['value'] for c in ('384','448')};acts['original']=r['original']
                acts['full']=acts['384'] if k in trust else (np.asarray(r['original'])+[0,0,len(tok.encode(q['question'],add_special_tokens=False).ids)]).tolist()
                actions[k,s]=acts
        for name,h in read(p/'native-tail/AUDIT.json')['receipts'].items():
            f=p/'native-tail'/name;assert hash_file(f)==h;s=int(f.stem.split('-')[-1])
            raw.update({(k,s):v['384'] for k,v in read(f)['rows'].items()})
    original=dataset(ids,trust,lambda k,s:(actions[k,s],raw.get((k,s))),refs,bank,tok,sy)
    accepted=np.zeros((2,len(ids)),bool);ground=accepted.copy();immediate=np.zeros_like(original['ref']);fees=np.zeros((*accepted.shape,2),int)
    for j,s in enumerate(sy):
        for i,k in enumerate(ids):
            if k in trust:continue
            r=expr[k,s];g=len(r['tokens']);fees[j,i]=[g,g+r['submitted']]
            accepted[j,i]=r['choice'] is not None;ground[j,i]=r['ground']
            immediate[j,i]=[r['correct'],g+r['emit'],g+r['emit']+r['query']+r['submitted']]
    return original,accepted,ground,immediate,fees


def after_expression(inputs,gate):
    original,exact,ground,immediate,fees=inputs;accept=exact if gate=='exact' else ground
    m=original['rewards'].copy();m[:,:,:,1:]+=fees[None];m[:,accept]=immediate[accept]
    data=dict(original,rewards=m);remain=~accept[original['j'],original['i']]
    for k in ('x','extra','j','i'):data[k]=original[k][remain]
    return data


def run(root):
    p=study_dir(root);mix=p/'mixed-budget';extra=mix/'extra-source';adapter=extra/'expression-adapter';out=adapter/'reinvestment';out.mkdir(exist_ok=True)
    reg=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),model=hash_file(adapter/'FROZEN.json'),
        source=hash_file(extra/'SOURCE.json'),gate=hash_file(extra/'FROZEN.json'),
        scope='Source-only fit on 270 additional families. After paid exact/grounded expression, early-accept the returned value, otherwise run original Q to native cap384. Closed answers terminate. Five question-bootstrap ridge heads estimate marginal hit and generated costs of 448 or full, with either native-only or paid actual 384 option scores. Include inputs, discarded probes and all expression calls. Use five question-family OOF predictions to select admission, observation and price; calibration budget 45% of Original70 generation (historical source-to-panel savings gap about four percentage points), total <=100%. Freeze weights before application to previously exposed 351. Compare to already frozen expression+448 and Original70. No reserved readout.'))
    ids=set(read(mix/'REGISTRATION.json')['order']);pl=read(extra/'REGISTRATION.json');ids.update(pl['hard']+pl['trusted'])
    bank={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines()) if q['id'] in ids}
    refs={}
    for name,h in read(legacy.OUTPUT/'AUDIT.json')['batch_hashes'].items():
        f=Path(name);assert hash_file(f)==h
        refs.update({(r['problem_id'],r['seed']):r for r in read(f)['arms']['original70']['rows'] if r['problem_id'] in ids})
    tok=Tokenizer.from_file(str(MODEL.with_name('tokenizer.json')))
    source=panel_inputs(root,p,'source',refs,bank,tok)
    group,fold=groups(source[0]['ids'],bank);best=None
    for gate in ('exact','grounded'):
        data=after_expression(source,gate);folds=fold[data['i']]
        for paid in (False,True):
            x,y,m=design(data,paid);pr=np.empty(y.shape)
            for f in range(5):
                tr=folds!=f;te=~tr
                pr[te]=predict(fit(x[tr],y[tr],group[data['i'][tr]]),x[te])
            for price in PRICES:
                actual,picks=allocate(data,m,pr,price);a=actual.sum(axis=1);b=data['ref'].sum(axis=1)
                rank=(max(0,(a[:,1]/(.45*b[:,1])).max()-1,(a[:,2]/b[:,2]).max()-1),
                      -min(a[:,0]-b[:,0]),-sum(a[:,0]),sum(a[:,1]),int(paid))
                if best is None or rank<best[0]:best=rank,gate,paid,price,actual
    _,gate,paid,price,actual=best;data=after_expression(source,gate);x,y,_=design(data,paid)
    seal=register(out/'FROZEN.json',dict(registration=reg,gate=gate,paid=paid,price=price,
        heads=fit(x,y,group[data['i']]),source_calibration=report(actual,data['ref'])))
    frozen=read(out/'FROZEN.json')
    tar=panel_inputs(root,p,'transfer',refs,bank,tok);d=after_expression(tar,frozen['gate']);x,_,m=design(d,frozen['paid'])
    actual,picks=allocate(d,m,predict(frozen['heads'],x),frozen['price'])
    row={s:{k:[actual[j,i].tolist(),d['ref'][j,i].tolist()] for i,k in enumerate(d['ids'])} for j,s in enumerate(pl['seeds'])}
    atomic(out/'TRANSFER.json',dict(frozen=seal,seeds=pl['seeds'],source_only=True,results=report(actual,d['ref']),
        open_action_counts=np.bincount(picks,minlength=3).tolist(),rows=row))
    print(gate,paid,price,frozen['source_calibration']['totals'],actual.sum(axis=1).tolist())


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
