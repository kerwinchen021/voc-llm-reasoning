"""Bounded native completion after fast executable exits: measure 480 and 512 on registered development."""
from fractions import Fraction
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import portable_voc
from collect_sciq_word_reviews import bind,register
from freeze_margin_stop import report
from measure_native_tail_budget import at_cap
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy
from voc_baseline.grading import grade_answer

CAPS=(448,480,512)
RULES=('retrieval','then_sample','supported_sample')


def combine(rules,cap,old,computed,expr,retr,k,s,options,answer,threshold):
    if (k,s) not in expr:return old[k,s], 'trusted'
    sample=expr[k,s];candidates=retr[k]['candidates'];query=sample['query'];lex=None
    if candidates:
        best=max(candidates,key=lambda v:v['similarity'])
        if best['similarity']>=threshold:lex=best
    if lex is not None:
        c=lex['index'];g=lex['length']+retr[k]['emit'][c]
        return [int(Fraction(options[c])==answer),g,g+2*query], 'retrieval'
    native=old[k,s] if cap==448 else computed[k,s,str(cap)]
    cost=np.asarray(native,int).copy();cost[2]+=query
    if rules=='retrieval':return cost,'native'
    g=len(sample['tokens']);t=sample['submitted']+g;take=sample['choice']
    if take is not None and (rules=='then_sample' or any(v['index']==take for v in candidates)):
        g+=sample['emit']
        return [sample['correct'],g,g+2*query+sample['submitted']],'sample'
    cost[1:]+=[g,t]
    return cost,'native'


def run(root):
    p=study_dir(root);mix=p/'mixed-budget';extra=mix/'extra-source';adapter=extra/'expression-adapter';ex=adapter/'executable';out=adapter/'extended';out.mkdir(exist_ok=True)
    lex=read(ex/'FROZEN.json');assert lex['ranker']=='lexical'
    reg=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),primitive=hash_file(Path(at_cap.__code__.co_filename)),
        ranked=hash_file(ex/'FROZEN.json'),adapter=hash_file(adapter/'FROZEN.json'),caps=list(CAPS),rules=list(RULES),
        scope='Compute executable shortlist and the fixed lexical threshold without a neural likelihood pass. Charge original program lookup plus new retrieval query on every unresolved question, plus full emitted winning trace and answer when returning a lexical hit; no emission for a rejected CPU calculation. Compare retrieval alone, extra one sampled expression on lexical rejection, or accept sampled value only when a different retrieved expression is available for its option (option agreement; shared mathematical forms possible). Charge every adapter token/input. Old native cap448 plus fresh cap480/512 from true Original70 trajectories, charge numeric read in full. On additional270 choose rule and cap using 47% source generation target (allow a 3pp transfer margin), total<=baseline, worst accuracy improvement then summed correctness. Freeze choice before the 351 follow-up. Other predefined grid results remain development only. No reserved questions.'))
    sp=read(extra/'REGISTRATION.json');dp=read(mix/'REGISTRATION.json');seeds=sp['seeds'];known=set(sp['hard']+sp['trusted']+dp['order'])
    bank={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines()) if q['id'] in known}
    refs={}
    for name,h in read(legacy.OUTPUT/'AUDIT.json')['batch_hashes'].items():
        f=Path(name);assert hash_file(f)==h
        refs.update({(v['problem_id'],v['seed']):v for v in read(f)['arms']['original70']['rows'] if v['problem_id'] in known})
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _,_,plan,_=bind(root);b=None;reports={};frozen=None
    for panel,ids,hard in [('source',sp['hard']+sp['trusted'],sp['hard']),('transfer',dp['order'],[k for k in dp['order'] if k not in dp['cheap']])]:
        old={};baseline={};expr={};retr={};computed={};receipts={};timing={}
        if panel=='source':
            for name,h in read(extra/'SOURCE.json')['receipts'].items():
                f=extra/name;assert hash_file(f)==h;s=int(f.stem.split('-')[-1])
                for k,r in read(f)['rows'].items():old[k,s]=r['actions']['448'];baseline[k,s]=r['actions']['original']
        else:
            site=root.parents[1]/'research-site-handoff/voc/assets/replays/mixed-budget/index.html'
            payload=json.loads(site.read_text().split('<script type="application/json" id="data">',1)[1].split('</script>',1)[0])
            assert payload['receipt']==hash_file(mix/'margin/SOURCE.json')
            for r in payload['items']:
                for s in seeds:
                    stage=r['seeds'][str(s)];old[r['id'],s]=stage['caps']['448']['value'];baseline[r['id'],s]=stage['original']
        for name,h in read(ex/(panel.upper()+'.json'))['receipts'].items():
            f=ex/name;assert hash_file(f)==h;retr.update(read(f)['rows'])
        for name,h in read(adapter/'AUDIT.json')['panels'][panel]['receipts'].items():
            f=adapter/panel/'adapted'/name;assert hash_file(f)==h;s=int(f.stem.split('-')[-1]);expr.update({(k,s):r for k,r in read(f)['rows'].items()})
        for s in seeds:
            wall=0.
            for i in range(0,len(hard),8):
                keys=hard[i:i+8];f=out/f'{panel}-{i//8:02d}-{s}.json'
                if not f.exists():
                    if b is None:b,_,_=v60.gate.backend_for(REG,plan)
                    tick=perf_counter();rows={}
                    for k in keys:
                        q=bank[k];opts=q['question'].rsplit(' Answer choices are ',1)[1].removesuffix('. Give the numerical value.').split(', ')
                        rows[k]={str(cap):at_cap(b,refs[k,s],cap,opts) for cap in CAPS[1:]}
                    atomic(f,dict(registration=reg,rows=rows,seconds=perf_counter()-tick))
                d=read(f);assert d['registration']==reg and set(d['rows'])==set(keys);receipts[f.name]=hash_file(f);wall+=d['seconds']
                for k,arms in d['rows'].items():
                    for c,v in arms.items():
                        q=bank[k];hit=grade_answer(v['text'],q['answer'],q['grader']).correct
                        computed[k,s,c]=[int(hit),v['gen'],v['total']+expr[k,s]['query']]
            timing[s]=wall
        co=np.array([[baseline[k,s] for k in ids] for s in seeds]);by={};best=None
        for cap in CAPS:
            for rule in RULES:
                actual=co.copy();routes={s:{} for s in seeds}
                for j,s in enumerate(seeds):
                    for i,k in enumerate(ids):
                        q=bank[k];opts=q['question'].rsplit(' Answer choices are ',1)[1].removesuffix('. Give the numerical value.').split(', ')
                        actual[j,i],route=combine(rule,cap,old,computed,expr,retr,k,s,opts,Fraction(q['answer']),lex['threshold'])
                        routes[s][route]=routes[s].get(route,0)+1
                nm=f'{rule}-{cap}';by[nm]=dict(result=report(actual,co),routes=routes)
                a=actual.sum(axis=1);baseline_sum=co.sum(axis=1)
                rank=(max(0,(a[:,1]/(.47*baseline_sum[:,1])).max()-1,(a[:,2]/baseline_sum[:,2]).max()-1),
                      -min(a[:,0]-baseline_sum[:,0]),-sum(a[:,0]),sum(a[:,1]))
                if best is None or rank<best[0]:best=rank,nm
        if panel=='source':
            frozen=register(out/'FROZEN.json',dict(registration=reg,choice=best[1],receipts=receipts))
        reports[panel]=dict(grid=by,receipts=receipts,component_seconds=timing)
        atomic(out/(panel.upper()+'.json'),reports[panel]);print(panel,best[1],flush=True)
    atomic(out/'AUDIT.json',dict(registration=reg,frozen=frozen,choice=read(out/'FROZEN.json')['choice'],source_only=True,seeds=seeds,
        reports={k:hash_file(out/(k.upper()+'.json')) for k in reports}))


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    with (root/'short-option-rotation-development/worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);run(root)
