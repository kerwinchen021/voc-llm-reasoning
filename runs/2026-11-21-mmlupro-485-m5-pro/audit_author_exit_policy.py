"""Bill the source-trained arithmetic exits against the full frozen continuation policy."""
from pathlib import Path
from zipfile import ZipFile
from fractions import Fraction
import json
import sys
import numpy as np
from tokenizers import Tokenizer
import freeze_abstention_budget as old
from fit_author_numeric_exit import rank
from fit_conservative_stop_budget import apply
from fit_stop_tail_value import dataset,predict
from collect_sciq_word_reviews import register
from freeze_margin_stop import report
from measure_executable_candidates import retrieve
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from run_expression_policy_pilot import setup
from stochastic_voc import mathqa_validation_extension_online as legacy


def run(root):
    p=study_dir(root);e=p/'mixed-budget/extra-source/expression-adapter';out=e/'author-exit';cutpath=e/'stop-release/value/conservative/FROZEN.json'
    cut=read(cutpath);m=read(cutpath.parent.parent/'FROZEN.json');assert hash_file(cutpath.parent.parent/'FROZEN.json')==cut['model']
    gate=read(out/'FROZEN.json');cfg=register(out/'POLICY.json',dict(code=hash_file(Path(__file__)),author_gate=hash_file(out/'FROZEN.json'),shortened=hash_file(cutpath),lexical=hash_file(e/'executable/FROZEN.json'),
        scope='Use the exact source-only frozen stop-tail weights and author-only 80% calibration rule. Only previously rejected lexical results can change. Pay two CPU query equivalents, winning checked trace + boxed emission, no numerical model call. Reproduce direct decisions from candidate rows and apply before native checkpoint. If both preliminary exposed development groups meet at both seeds with unchanged threshold, then evaluate already exposed transfer175 and report diagnostic only. Source270 fallback final fit is in-sample; previous OOF results retained separately. Failures are preserved.'))
    with ZipFile(old.MATHQA) as z:author=json.loads(z.read('train.json'))
    bank={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    lex=read(e/'executable/FROZEN.json')['threshold'];tok=Tokenizer.from_file(str(MODEL.with_name('tokenizer.json')));encode=lambda t:tok.encode(t,add_special_tokens=False).ids
    results={};continued=True
    for panel in ('source','transfer','transfer175'):
        if panel=='transfer175':
            if not continued:break
            folder=cutpath.parent/'transfer175';au=read(folder/'AUDIT.json');values={};refs={};reg=read(e/'reserved-transfer/FROZEN.json');ids=reg['hard']+reg['cheap']
            for name,h in au['receipts'].items():
                f=folder/name;assert hash_file(f)==h;s=int(f.stem.split('-')[0])
                for k,v in read(f)['rows'].items():values[k,s]=v['metrics'];refs[k,s]=v['original']
            v=np.array([[values[k,s] for k in ids] for s in reg['seeds']]);base=np.array([[refs[k,s] for k in ids] for s in reg['seeds']])
            *_,library,index=setup(p,bank);entries={}
            for k in reg['hard']:
                question=bank[k]['question'];pool,opts=retrieve(question,library,index,encode)
                entries[k]=dict(candidates=pool,query=len(encode(question)),emit=[len(encode(r'\boxed{'+o+'}')) for o in opts])
        else:
            d=dataset(root,p,panel,e,bank);ids=d['ids'];v,_=apply(d,predict(m['model'],d['x']),cut['cut']);base=d['ref'];entries={}
            for name,h in read(e/'executable'/(panel.upper()+'.json'))['receipts'].items():
                f=e/'executable'/name;assert hash_file(f)==h;entries.update(read(f)['rows'])
        prev=v.copy();changes={}
        for k,r in entries.items():
            pool=r['candidates'];q=bank[k];stem,menu=q['question'].rsplit(' Answer choices are ',1);opts=menu.removesuffix('. Give the numerical value.').split(', ')
            if not pool or max(v['similarity'] for v in pool)>=lex:continue
            c,score=rank(pool,stem,opts,author,gate['model'])
            if gate['cut'] is None or score<gate['cut']:continue
            best=max((v for v in pool if v['index']==c),key=lambda v:v['similarity'])
            g=best['length']+r['emit'][c];correct=int(Fraction(opts[c])==Fraction(q['answer']))
            i=ids.index(k);v[:,i]=[correct,g,g+2*r['query']]
            changes[k]=dict(option=opts[c],trace=best['trace'],score=score,before=prev[:,i].tolist(),after=v[:,i].tolist())
        metrics=report(v,base);continued=continued and metrics['meets']
        results[panel]=dict(result=metrics,before=prev.sum(axis=1).tolist(),changes=changes)
    atomic(out/'POLICY_AUDIT.json',dict(policy=cfg,panels=results,evaluated175='transfer175' in results))
    print([(k,v['result']['totals'],v['result']['meets']) for k,v in results.items()])


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
