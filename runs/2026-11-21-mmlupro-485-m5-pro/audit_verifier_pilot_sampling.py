"""Separate pilot composition from actual live batching on exposed MathQA."""
import json
from pathlib import Path
import sys
import numpy as np
from transformers import AutoTokenizer
from collect_sciq_word_reviews import register
from evaluate_rotated_option_adapter import incumbent,policy
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy


def run(root):
    p=study_dir(root);e=p/'mixed-budget/extra-source/expression-adapter';v=e/'option-adapter/verifier'
    out=v/'live-math16'
    a=read(v/'evaluation/AUDIT.json');live=read(out/'AUDIT.json');frozen=read(v/'evaluation/FROZEN.json')
    reg=register(out/'SAMPLE_REGISTRATION.json',dict(code=hash_file(Path(__file__)),ledger=hash_file(out/'RECONCILED.json'),policy=a['frozen'],
        repetitions=10000,seed=104089,scope='Descriptive post-pilot repeated draws of 4 trusted and 12 originally model-routed questions without replacement from the 175 already exposed. Both seeds share each draw. Compare planned 16, its measured costs and original whole175 replay. No tuning or independent result.'))
    bank={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    ids,current,ref,eligible=incumbent(root,p,e,bank,'transfer175')
    responses={}
    for name,h in a['receipts'].items():
        if name.startswith('transfer175-'):
            file=v/'evaluation'/name;assert hash_file(file)==h;responses.update(read(file)['rows'])
    tok=AutoTokenizer.from_pretrained(str(MODEL.parent),local_files_only=True)
    all_values,_=policy(ids,current,ref,responses,bank,tok,frozen['cut'])
    assert all_values.sum(axis=1).tolist()==a['panels']['transfer175']['result']['totals']
    population=read(e/'reserved-transfer/FROZEN.json')
    planned=read(e/'reserved-transfer/live16/REGISTRATION.json')['ids'];ix=[ids.index(k) for k in planned]
    sampled=all_values[:,ix].sum(axis=1);orig=ref[:,ix].sum(axis=1)
    measured=live['panels']['MathQA']['paired'];ledger=read(out/'RECONCILED.json')['paired']['MathQA']
    for s,seed in enumerate(live['seeds']):
        assert sampled[s].tolist()==np.array([row['replay'] for row in ledger[str(seed)].values()]).sum(axis=0).tolist()
    rng=np.random.default_rng(104089)
    strata=[]
    for group,size in [('hard',12),('cheap',4)]:
        pool=np.array([ids.index(k) for k in population[group]])
        positions=np.argsort(rng.random((10000,len(pool))),axis=1)[:,:size]
        strata.append(pool[positions])
    draws=np.column_stack(strata);c=all_values[:,draws].sum(axis=2);b=ref[:,draws].sum(axis=2)
    gains=c[:,:,0]-b[:,:,0];saving=100*(1-c[:,:,1]/b[:,:,1]);delta=sampled[:,0]-orig[:,0]
    passes=(gains>0)&(saving>=50)&(c[:,:,2]<=b[:,:,2])
    atomic(out/'SAMPLING.json',dict(registration=reg,original_replay=orig.tolist(),candidate_replay=sampled.tolist(),
        live=measured,all_175=a['panels']['transfer175']['result']['totals'],
        stratified_pass_rate_by_seed=passes.mean(axis=1).tolist(),joint_pass_rate=float(passes.all(axis=0).mean()),
        rank_of_pilot_accuracy_gain=(gains<=delta[:,None]).mean(axis=1).tolist(),
        replay_savings_percent_interval=np.quantile(saving,[.025,.975],axis=1).T.tolist()))
    print(orig.tolist(),sampled.tolist(),float(passes.all(axis=0).mean()))


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
