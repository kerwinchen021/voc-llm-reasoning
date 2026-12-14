"""Export descriptive pure-configuration contrasts from an audited benchmark."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.audit_compare_study import digest,require


def contrast(candidate,reference):
    require(candidate['query_count']==reference['query_count'],
            'Pure configurations must cover the same audited cohort')
    metrics=('accuracy','full_generated_tokens','gpu_usd_per_query',
             'request_latency_mean_seconds')
    result={'candidate':candidate['configuration_id'],
        'reference':reference['configuration_id'],'questions':candidate['query_count'],
        'candidate_correct_count':round(candidate['query_count']*candidate['accuracy']),
        'reference_correct_count':round(reference['query_count']*reference['accuracy']),
        'candidate_metrics':{k:candidate[k] for k in metrics},
        'reference_metrics':{k:reference[k] for k in metrics},
        'accuracy_difference_pp':100*(candidate['accuracy']-reference['accuracy']),
        'same_sample_accuracy':candidate['accuracy']==reference['accuracy']}
    for key,field in [('full_token','full_generated_tokens'),
                      ('gpu_dollar','gpu_usd_per_query'),
                      ('mean_latency','request_latency_mean_seconds')]:
        require(reference[field]>0,'Resource comparison requires a positive reference')
        result[key+'_saving_percent']=100*(1-candidate[field]/reference[field])
    return result


def compare(audit_path):
    audit_path=Path(audit_path);audit=json.loads(audit_path.read_text())
    require(audit['status']=='passed' and audit['raw_files_rewritten'] is False,
            'Require an audited real resource benchmark')
    points={p['configuration_id']:p for p in audit['summary']['configurations']}
    def get(model,policy,batch):
        name=f'Qwen/Qwen3-{model}::{policy}_batch_{batch}'
        require(name in points,'Requested pure configuration was not measured: '+name)
        return points[name]
    comparisons=[]
    for policy in ('BudgetVoC_lambda_0.1','FullBudgetVoC_lambda_0.1'):
        for baseline in ('Fixed_512','Fixed_1536'):
            for batch in (1,4,8):
                comparisons.append(contrast(get('0.6B',policy,batch),get('0.6B',baseline,batch)))
    for model in ('0.6B','1.7B','4B'):
        for batch in (1,4,8):
            comparisons.append(contrast(get(model,'Fixed_128',batch),get(model,'Fixed_1536',batch)))
    for batch in (1,4,8):
        comparisons.append(contrast(get('4B','Fixed_0',batch),get('1.7B','Fixed_1536',batch)))
    comparisons.append(contrast(get('4B','Fixed_128',8),get('4B','Fixed_128',4)))
    return {'source_audit_sha256':digest(audit_path),'source_sha256':digest(__file__),
        'contrasts':comparisons,'post_hoc_descriptive_comparisons':True,
        'scope':'Pure configuration differences on the same small development cohort, one repeat. No configuration removed. Not independent primary results or precise cost/time confidence intervals.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();result=compare(args.audit)
    with Path(args.output).open('x') as handle:
        handle.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'contrasts':len(result['contrasts']),'scope':'descriptive pure configurations'}))


if __name__=='__main__':main()
