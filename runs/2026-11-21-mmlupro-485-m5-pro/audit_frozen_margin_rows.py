"""Reapply the frozen model and separate the routing gains from the historical program branch."""
from collections import defaultdict
from pathlib import Path
import json
import sys

import numpy as np
from tokenizers import Tokenizer
from freeze_margin_stop import ACTIONS,allocate,dataset,design,predict
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy


def run(root):
    p=study_dir(root);mix=p/'mixed-budget';out=mix/'extra-source'
    fit=read(out/'FROZEN.json');transfer=read(out/'TRANSFER.json');source=read(out/'SOURCE.json')
    assert hash_file(out/'FROZEN.json')==transfer['frozen']
    tok=Tokenizer.from_file(str(MODEL.with_name('tokenizer.json')))
    extras=read(out/'REGISTRATION.json');target=read(mix/'REGISTRATION.json')
    ids=target['order'];trusted=set(target['cheap']);seeds=source['seeds']
    bank={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines()) if q['id'] in ids}
    refs={}
    for f,h in read(legacy.OUTPUT/'AUDIT.json')['batch_hashes'].items():
        assert hash_file(Path(f))==h
        for r in read(Path(f))['arms']['original70']['rows']:
            if r['problem_id'] in bank:refs[r['problem_id'],r['seed']]=r
    site=Path(__file__).resolve().parents[2]/'research-site-handoff/voc/assets/replays/mixed-budget/index.html'
    visual=json.loads(site.read_text().split('<script type="application/json" id="data">',1)[1].split('</script>',1)[0])
    rr={r['id']:r for r in visual['items']};small={}
    for f,h in read(p/'native-tail/AUDIT.json')['receipts'].items():
        path=p/'native-tail'/f;assert hash_file(path)==h
        sj=int(path.stem.split('-')[-1]);small.update({(k,sj):v['384'] for k,v in read(path)['rows'].items()})
    def load_row(k,s):
        r=rr[k]['seeds'][str(s)];metrics={c:r['caps'][c]['value'] for c in ACTIONS[:2]}
        metrics['original']=r['original'];metrics['full']=metrics['384'] if k in trusted else (
            np.asarray(r['original'])+[0,0,len(tok.encode(bank[k]['question'],add_special_tokens=False).ids)]).tolist()
        return metrics,small.get((k,s))
    dev=dataset(ids,trusted,load_row,refs,bank,tok,seeds)
    x,_,metrics=design(dev,fit['paid'])
    actual,sel=allocate(dev,metrics,predict(fit['heads'],x),fit['price'])
    assert actual.sum(axis=1).tolist()==transfer['result']['totals']
    selected={(j,i):ACTIONS[a] for j,i,a in zip(dev['j'],dev['i'],sel,strict=True)}
    rows={};summary={}
    for j,s in enumerate(seeds):
        counts=defaultdict(lambda:np.zeros(5,int))
        cases={}
        for i,k in enumerate(ids):
            r=rr[k]['seeds'][str(s)];route=r['action'];prefix=r['caps']['384']['phase']
            action=selected.get((j,i),'trusted' if k in trusted else 'closed384')
            a=actual[j,i];b=dev['ref'][j,i];delta=int(a[0]-b[0])
            record=[1,int(delta>0),int(delta<0),int(a[1]-b[1]),int(a[2]-b[2])]
            for g in ('total',('trusted' if k in trusted else 'unresolved'),'phase/'+prefix,'original_action/'+route,'selected/'+action):
                counts[g]+=record
            cases[k]=dict(action=action,phase=prefix,original_action=route,candidate=a.tolist(),original=b.tolist())
        rows[s]=cases;summary[s]={k:v.tolist() for k,v in counts.items()}
    # Source estimates selected the price on OOF predictions. Only the frozen symbolic branch has no fold-dependent outcome.
    sy=set(extras['trusted']);add={}
    for j,s in enumerate(seeds):
        trusted_hits=np.zeros((2,3),int)
        for f,h in source['receipts'].items():
            if not f.endswith(f'-{s}.json'):continue
            path=out/f;assert hash_file(path)==h
            for k,r in read(path)['rows'].items():
                if k in sy:trusted_hits+=np.array([r['actions']['384'],r['actions']['original']])
        group=fit['source_calibration']
        untrusted=np.array([group['totals'][j],group['reference'][j]])-trusted_hits
        add[s]=dict(trusted=trusted_hits.tolist(),unresolved=untrusted.tolist())
    atomic(out/'DECISIONS.json',dict(code=hash_file(Path(__file__)),frozen=transfer['frozen'],transfer=hash_file(out/'TRANSFER.json'),source=hash_file(out/'SOURCE.json'),
        fields=['n','wins','losses','generated_delta','total_delta'],development=summary,source_calibration_by_stratum=add,rows=rows))
    print({s:{k:v for k,v in rows.items() if k in ('trusted','unresolved') or k.startswith('phase/')} for s,rows in summary.items()})


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
