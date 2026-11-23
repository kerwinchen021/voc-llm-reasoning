"""Generate the private, offline MathQA replay from identified receipts."""
import json
from pathlib import Path
import sys

import numpy as np
from transformers import AutoTokenizer
import audit_archived_math_concordance as archive
from measure_prefix_calculation import study_dir
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from voc_baseline.data import Problem
from voc_baseline.grading import grade_answer


def build(root,template,dest):
    p=study_dir(root);mixed=p/'mixed-budget';measure=mixed/'margin'
    plan=read(mixed/'REGISTRATION.json');src=read(mixed/'SOURCE.json');margin=read(measure/'SOURCE.json')
    ids=plan['order'];trusted=set(plan['cheap']);seeds=plan['seeds'];hard=[k for k in ids if k not in trusted]
    native=read(p/'native-tail/AUDIT.json');legacy=archive.legacy
    data={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines()) if q['id'] in ids}
    tok=AutoTokenizer.from_pretrained(str(MODEL.parent),local_files_only=True)
    def tokens(t):return len(tok.encode(t,add_special_tokens=False))
    def decode(seq):return tok.decode(seq,skip_special_tokens=True)
    rows={k:dict(id=k,question=data[k]['question'],answer=data[k]['answer'],trusted=k in trusted,seeds={}) for k in ids}
    refs={}
    for name,h in read(legacy.OUTPUT/'AUDIT.json')['batch_hashes'].items():
        f=Path(name);assert hash_file(f)==h;d=read(f)
        for k,o,c in zip(d['ids'],d['arms']['original70']['rows'],d['arms']['candidate']['rows'],strict=True):
            if k not in rows:continue
            q=data[k];problem=Problem(k,q['question'],q['answer'],q['grader'])
            hit,g=legacy.regrade(o,problem);total=g+archive.submitted.inputs(o,q['question'],tok)[1]
            raw=o['raw']
            record=dict(original=[hit,g,total],output=raw['answer']['text'],caps={})
            rows[k]['seeds'][str(d['seed'])]=record
            if k in trusted:
                hit,g=legacy.regrade(c,problem);output=r'\boxed{'+str(c['prediction'])+'}'
                emit=tokens(output);upper=archive.submitted.inputs(c,q['question'],tok)[1]
                v=dict(value=[hit,g+emit,g+emit+tokens(q['question'])+upper],output=output,phase=c['route'])
                record['caps']={str(cap):v for cap in (384,416,448)};record['action']=c['route']
            else:
                record.update(action=raw['action'],initial=decode(o['original_state']['reasoning']))
                refs[k,d['seed']]=raw
    for s in seeds:
        for i in range(0,len(hard),8):
            name=f'{i//8:02d}-{s}.json';a=p/'native-tail'/name;b=measure/name
            assert hash_file(a)==native['receipts'][name] and hash_file(b)==margin['receipts'][name]
            old,new=read(a)['rows'],read(b)['rows']
            for k in hard[i:i+8]:
                q=data[k];r=rows[k]['seeds'][str(s)];raw=refs[k,s];cont=(raw.get('continuation') or {}).get('token_ids',[])
                for c in (384,416,448):
                    v=old[k]['384'] if c==384 else new[k]['actions'][str(c)]
                    hit=grade_answer(v['text'],q['answer'],q['grader']).correct
                    r['caps'][str(c)]=dict(output=v['text'],phase=v['phase'],value=[int(hit),v['gen'],v['total']+tokens(q['question'])],
                        intervention=decode(cont[:c]),answer_prefix=decode(raw['answer']['token_ids'][:max(0,c-len(cont))]))
    totals={'original':src['reference'],'384':src['fixed']['384'],**margin['by_cap']}
    for j,s in enumerate(seeds):
        for key,v in totals.items():
            rec=[r['seeds'][str(s)] for r in rows.values()]
            assert np.sum([x['original'] if key=='original' else x['caps'][key]['value'] for x in rec],axis=0).tolist()==v[j]
    payload=json.dumps(dict(items=list(rows.values()),totals=totals,seeds=seeds,receipt=hash_file(measure/'SOURCE.json')),
                       ensure_ascii=False,separators=(',',':')).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(template.read_text().replace('__PAYLOAD__',payload))
    dest.chmod(0o600)
    print(len(rows),dest.stat().st_size,hash_file(dest))


if __name__=='__main__':build(*(Path(v).resolve() for v in sys.argv[1:]))
