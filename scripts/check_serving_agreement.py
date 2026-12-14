"""Describe prefix/action agreement without dropping unequal service executions."""
from pathlib import Path
import argparse,csv,json
from scripts.audit_compare_study import digest,require


def check(public,output):
    public,output=Path(public),Path(output);audit=json.loads((public/'AUDIT.json').read_text())
    require(audit['status']=='passed','Require audited service requests')
    analysis=json.loads((public/'analysis/ANALYSIS.json').read_text());baseline=analysis['primary_direct_contrast']['baseline']
    raw={};requests={}
    for p in analysis['points']:
        cid=p['configuration_id'];path=public/'run/test'/cid.split('::')[-1]/'batches.jsonl';raw[str(path)]=digest(path)
        rows=[q for line in path.read_text().splitlines() for q in json.loads(line)['queries']]
        requests[cid]={q['problem_id']:q for q in rows};require(len(requests[cid])==analysis['questions'],'Incomplete questions')
    reference=requests[baseline];results=[]
    for cid,rows in requests.items():
        if cid==baseline:continue
        require(set(rows)==set(reference),'Unpaired question set');examples=[];counts=dict(same_prefix=0,same_action=0,same_prefix_and_action=0,same_prefix_action_seed=0,
            correctness_discordant_same_prefix_action_seed=0,candidate_only_correct=0,baseline_only_correct=0)
        for pid,q in rows.items():
            b=reference[pid];prefix=(q['state']['prompt'],q['state']['reasoning'])==(b['state']['prompt'],b['state']['reasoning'])
            action=q['decision']['action_id']==b['decision']['action_id'];seed=q['action_record']['seed']==b['action_record']['seed']
            counts['same_prefix']+=prefix;counts['same_action']+=action;counts['same_prefix_and_action']+=prefix and action
            counts['same_prefix_action_seed']+=prefix and action and seed
            counts['candidate_only_correct']+=bool(q['correct'] and not b['correct']);counts['baseline_only_correct']+=bool(b['correct'] and not q['correct'])
            if prefix and action and seed and q['correct']!=b['correct']:
                counts['correctness_discordant_same_prefix_action_seed']+=1
                examples.append(dict(problem_id=pid,action_id=q['decision']['action_id'],seed=q['action_record']['seed'],
                    candidate_prediction=q['action_record']['prediction'],baseline_prediction=b['action_record']['prediction'],
                    candidate_correct=q['correct'],baseline_correct=b['correct']))
        results.append(dict(configuration_id=cid,reference=baseline,questions=len(rows),**counts,discordant_examples=examples))
    report=dict(status='complete',records=results,raw_sha256=raw,audit_sha256=digest(public/'AUDIT.json'),source_sha256=digest(__file__),
        raw_files_rewritten=False,questions_dropped=0,independent_repeated_policy_experiment=False,
        scope='All policy executions are retained. These are observed service agreements at matched questions and, when possible, identical prefix/action/declared seed. They are not independent repeated-policy estimates or a causal estimate of action-induced corrections. Different completions at the same declared seed were observed; no unmeasured implementation cause is assigned.')
    output.write_text(json.dumps(report,indent=2)+'\n')
    with output.with_suffix('.csv').open('w') as f:
        keys=[k for k in results[0] if k!='discordant_examples'];w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows({k:r[k] for k in keys} for r in results)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--public',required=True);p.add_argument('--output',required=True);a=p.parse_args();r=check(a.public,a.output)
    print(json.dumps(dict(status=r['status'],comparisons=len(r['records']))))
