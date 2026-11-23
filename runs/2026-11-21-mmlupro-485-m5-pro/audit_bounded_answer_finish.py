"""Replay a short paid continuation only when the model is already producing its final answer."""
from fractions import Fraction
import json
from pathlib import Path
import sys
import numpy as np
from tokenizers import Tokenizer
from audit_native_commitment import BOX
from collect_sciq_word_reviews import register
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy
from voc_baseline.grading import grade_answer


def extension(row,tokenizer,question,cap,extra,receipt,baseline):
    if not extra or not receipt or receipt['phase']!='answer':return baseline,False,False
    state=row['original_state'];raw=row['raw']
    cont=(raw.get('continuation') or {}).get('token_ids',[])
    consumed=cap-len(cont);ids=raw['answer']['token_ids']
    assert 0<consumed<len(ids) and receipt['read']
    base=(len(state['prompt'])+len(state['reasoning']) if raw['action']=='STOP' else len(raw['intervention_prefix_token_ids']))
    resubmit=base+len(raw['finalization_token_ids'])+consumed
    q=question['question'];allowed={Fraction(v) for v in q.rsplit(' Answer choices are ',1)[1].removesuffix('. Give the numerical value.').split(', ')}
    limit=min(consumed+extra,len(ids));end=consumed;text='';done=False
    for end in list(range(consumed+8,limit,8))+[limit]:
        text=tokenizer.decode(ids[:end],skip_special_tokens=True)
        for literal in BOX.findall(text):
            try:value=Fraction(literal.replace(',',''))
            except (ValueError,ZeroDivisionError):continue
            if value in allowed:done=True;break
        if done or end==len(ids):break
    finished=done or end==len(ids);steps=end-consumed
    a=np.asarray(baseline,int).copy()
    a[1:]+=[steps,steps+resubmit]
    if finished:
        # The numerical read on the saved earlier prefix is only executed if the attempt fails.
        readout=receipt['read'];a[0]=int(grade_answer(text,question['answer'],question['grader']).correct)
        a[1:]-=[readout['generated'],readout['generated']+readout['submitted']]
    return a,True,finished


def run(root):
    p=study_dir(root);mix=p/'mixed-budget';extra=mix/'extra-source';out=extra/'natural-finish';out.mkdir(exist_ok=True)
    reg=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),source=hash_file(extra/'SOURCE.json'),
        previous=hash_file(extra/'DECISIONS.json'),caps=[384,448],extensions=[0,16,32,64],
        scope='Only already-open answer-phase states: retain token IDs of the cap context, pay full resubmission and sample up to K extra tokens. Inspect every eight tokens or at last available token. If EOS/original answer limit or an offered numeric box is reached, use that text; otherwise pay the original registered five-option read on the saved cap context. All failed extra generation is billed. Use existing native sampled tokens as counterfactual uninterrupted trajectory, no wall or new sampling claim. Fixed grid. Choose on separate 270 source, freeze configuration, apply to prior 351 development. No reserved readouts.'))
    splan=read(extra/'REGISTRATION.json');dplan=read(mix/'REGISTRATION.json')
    inputs=[('additional270',splan['hard']+splan['trusted'],set(splan['trusted'])),('prior351',dplan['order'],set(dplan['cheap']))]
    lookup=set(inputs[0][1]+inputs[1][1]);data={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines()) if q['id'] in lookup}
    tok=Tokenizer.from_file(str(MODEL.with_name('tokenizer.json')));refs={}
    for path,h in read(legacy.OUTPUT/'AUDIT.json')['batch_hashes'].items():
        f=Path(path);assert hash_file(f)==h
        for r in read(f)['arms']['original70']['rows']:
            if r['problem_id'] in lookup:refs[r['problem_id'],r['seed']]=r
    seeds=splan['seeds'];summary={};frozen=None
    for panel,ids,trusted in inputs:
        base={};calls={};target={}
        if panel=='additional270':
            for name,h in read(extra/'SOURCE.json')['receipts'].items():
                f=extra/name;assert hash_file(f)==h;seed=int(f.stem.split('-')[-1])
                for k,row in read(f)['rows'].items():
                    base[k,seed]=row['actions'];calls[k,seed]=row['calls'];target[k,seed]=row['actions']['original']
        else:
            site=Path(__file__).resolve().parents[2]/'research-site-handoff/voc/assets/replays/mixed-budget/index.html'
            decoded=json.loads(site.read_text().split('<script type="application/json" id="data">',1)[1].split('</script>',1)[0])
            assert decoded['receipt']==hash_file(mix/'margin/SOURCE.json')
            for row in decoded['items']:
                k=row['id']
                for seed in seeds:
                    state=row['seeds'][str(seed)];base[k,seed]={c:v['value'] for c,v in state['caps'].items()}
                    calls[k,seed]={};target[k,seed]=state['original']
            for folder,receipt,cap in ((p/'native-tail','AUDIT','384'),(mix/'margin','SOURCE','448')):
                for name,h in read(folder/(receipt+'.json'))['receipts'].items():
                    f=folder/name;assert hash_file(f)==h;seed=int(f.stem.split('-')[-1])
                    for k,row in read(f)['rows'].items():calls[k,seed][cap]=(row if cap=='384' else row['actions'])[cap]
        ref=np.array([[target[k,s] for k in ids] for s in seeds]);baseline=ref.sum(axis=1);results={};best=None
        for cap in (384,448):
            c=str(cap)
            for n in (0,16,32,64):
                a=ref.copy();attempts=[];finishes=[]
                for j,seed in enumerate(seeds):
                    invoked=done=0
                    for i,k in enumerate(ids):
                        v,started,end=extension(refs[k,seed],tok,data[k],cap,n,calls[k,seed].get(c),base[k,seed][c])
                        a[j,i]=v;invoked+=started;done+=end
                    attempts.append(invoked);finishes.append(done)
                total=a.sum(axis=1)
                over=max(0,(2*total[:,1]/baseline[:,1]).max()-1,(total[:,2]/baseline[:,2]).max()-1)
                key=(over,-min(total[:,0]-baseline[:,0]),-sum(total[:,0]),sum(total[:,1]),n)
                label=f'{cap}+{n}'
                results[label]=dict(totals=total.tolist(),attempts=attempts,finished=finishes,
                                     meets=bool(over==0 and np.all(total[:,0]>baseline[:,0])))
                if best is None or key<best[0]:best=key,label
        if panel=='additional270':
            freeze=register(out/'CONFIG.json',dict(registration=reg,choice=best[1],source=hash_file(extra/'SOURCE.json')))
            frozen=read(out/'CONFIG.json')['choice']
        summary[panel]=dict(reference=baseline.tolist(),grid=results,frozen_result=results[frozen])
    atomic(out/'AUDIT.json',dict(registration=reg,config=freeze,choice=frozen,seeds=seeds,source_only=True,by_panel=summary))
    print(frozen,{k:v['frozen_result'] for k,v in summary.items()})


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
