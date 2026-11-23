"""Regrade paired live outputs and reconstruct probe charges from real submitted prompts."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from transformers import AutoTokenizer
from audit_original_replacement import call_ledger
from collect_sciq_word_reviews import bind
from evaluate_numeric_candidate_verifier import resolved_choice
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from run_resume16_transfer import panels
from stochastic_voc import mathqa_validation_extension_online as legacy
from train_numeric_candidate_verifier import contexts
from voc_baseline.grading import grade_answer


def run(root,scope):
    e=study_dir(root)/'mixed-budget/extra-source/expression-adapter';ver=e/'option-adapter/verifier';out=ver/('live-'+scope)
    audit=read(out/'AUDIT.json');tok=AutoTokenizer.from_pretrained(str(MODEL.parent),local_files_only=True)
    bank={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    estimates={}
    if scope=='math16':
        est=e/'stop-release/value/conservative/transfer175'
        for name,h in read(est/'AUDIT.json')['receipts'].items():
            f=est/name;assert hash_file(f)==h;s=int(f.stem.split('-')[0])
            for k,z in read(f)['rows'].items():estimates[k,s]=z['metrics'].copy()
        evaluation=ver/'evaluation';stats=read(evaluation/'AUDIT.json')
        cut=read(evaluation/'FROZEN.json')['cut']
        for name,h in stats['receipts'].items():
            if not name.startswith('transfer175-'):continue
            f=evaluation/name;assert hash_file(f)==h
            for k,record in read(f)['rows'].items():
                q=bank[k];query=len(tok.encode(q['question'],add_special_tokens=False))
                gen=record['emitted_letters'];paid=record['submitted']+gen
                for s in audit['seeds']:
                    row=estimates[k,s];row[1]+=gen;row[2]+=paid
                    if record['margin']>=cut:
                        choice=options(q['question'])[record['choice']]
                        hit=int(grade_answer(r'\boxed{'+choice+'}',q['answer'],q['grader']).correct)
                        row[:]=[hit,gen+record['emit'],2*query+paid+record['emit']]
    else:
        bank={q['id']:q for _,qs,_,_,_ in panels(root,bind(root)[0]).values() for q in qs}
    by={};details={}
    for name,h in audit['receipts'].items():
        file=out/name;assert hash_file(file)==h;d=read(file);s=int(file.stem.split('-')[-1]);panel=name.rsplit('-',2)[0]
        counts=by.setdefault(panel,{}).setdefault(s,Counter())
        original=d['arms']['original']['rows'];candidate=d['arms']['candidate']['rows'];assert set(original)==set(candidate)
        for k,c in candidate.items():
            q=bank[k];o=original[k];oc=call_ledger(o['original'])
            assert [sum(x for x,_ in oc),sum(g for _,g in oc)]==o['calls'][0]
            query=len(tok.encode(q['question'],add_special_tokens=False))
            assert c['calls'][0]==[query,0]
            if c['route'] in ('retrieval','native'):assert c['calls'][1]==[query,0]
            if 'verifier' in c:
                probe=c['verifier'];opts=options(q['question']);stem=q['question'].rsplit(' Answer choices are ',1)[0]
                slots=contexts(tok,stem,opts);billed=len(slots)*max(map(len,slots));assert c['calls'][2]==[billed,len(opts)]
                index=resolved_choice(probe['prob'],opts);assert index==probe['choice']
                counts['probed']+=1;counts['direct']+=int(c['direct']);counts['discarded_lookahead']+=c.get('early_stop_lookahead',0)
                if c['direct']:
                    assert c['text']==r'\boxed{'+opts[index]+'}'
                    assert c['calls'][3:]==[[0,len(tok.encode(c['text'],add_special_tokens=False))]]
            pair={}
            for arm,z in [('original',o),('candidate',c)]:
                hit=int(grade_answer(z['text'],q['answer'],q['grader']).correct);g=sum(v for _,v in z['calls']);t=g+sum(v for v,_ in z['calls'])
                pair[arm]=[hit,g,t]
                for field,num in zip(('correct','gen','total'),pair[arm],strict=True):counts[arm+'_'+field]+=num
            counts['questions']+=1
            if estimates:
                est=estimates[k,s];pair['replay']=est
                for idx,field in [(1,'gen'),(2,'total')]:counts[field+'_abs_error']+=abs(est[idx]-pair['candidate'][idx])
                counts['same_correct']+=int(est[0]==pair['candidate'][0])
            details.setdefault(panel,{}).setdefault(s,{})[k]=pair
        for arm in ('original','candidate'):counts[arm+'_seconds']+=d['arms'][arm]['seconds']
    for panel,ss in by.items():
        for j,s in enumerate(audit['seeds']):
            c=ss[s];d=audit['panels'][panel]
            for arm,label in [('original','reference'),('candidate','totals')]:
                assert [c[arm+'_'+k] for k in ('correct','gen','total')]==d['paired'][label][j] and abs(c[arm+'_seconds']-d['seconds'][arm][j])<1e-6
            if estimates:c['replay_generation_wape']=c['gen_abs_error']/c['candidate_gen'];c['replay_total_wape']=c['total_abs_error']/c['candidate_total']
    atomic(out/'RECONCILED.json',dict(audit=hash_file(out/'AUDIT.json'),by_panel=by,paired=details))
    print({k:[(v['original_correct'],v['candidate_correct']) for v in ss.values()] for k,ss in by.items()})


if __name__=='__main__':run(Path(sys.argv[1]).resolve(),sys.argv[2])
