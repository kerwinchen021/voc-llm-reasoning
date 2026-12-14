"""Describe saved action values; never select another deployment policy.

Targets are noisy two-repeat means. A same-rollout maximum is optimistic.
Leave-one-repeat selection is scored on the omitted repeat and is a separate
diagnostic, not an upper bound or a deployable oracle. Negative gaps are kept.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
import math
from pathlib import Path

from scripts.audit_compare_study import audit_collection, digest, require
from voc_controller.pipeline import utility


def oracle_diagnostics(action_values):
    """Action order supplies a deterministic, outcome-independent tie break."""
    actions=list(action_values)
    counts={len(values) for values in action_values.values()}
    if len(counts)!=1 or not actions or next(iter(counts))<2:
        raise ValueError('Need matching complete action repeats, at least two')
    n=next(iter(counts))
    means={a:sum(action_values[a])/n for a in actions}
    chosen=[];scored=[]
    for held_out in range(n):
        winner=max(actions,key=lambda a:sum(v for i,v in enumerate(action_values[a]) if i!=held_out)/(n-1))
        chosen.append(winner);scored.append(action_values[winner][held_out])
    return {'same_repeat_optimistic_max':max(means.values()),
            'leave_one_repeat_out_score':sum(scored)/n,
            'leave_one_repeat_out_action_counts':dict(Counter(chosen))}


def rmse(values):
    return math.sqrt(sum(values)/len(values)) if values else None


def diagnose(directory, models_directory):
    manifest,items,rows,_=audit_collection(directory,'compare')
    require(manifest.get('graders')==['numeric_v2'], 'Expected frozen primary grading')
    groups=defaultdict(lambda:defaultdict(list))
    for row in rows:groups[row['state_id']][row['action']].append(row)
    artifacts={}
    for path in Path(models_directory).glob('*.json'):
        artifact=json.loads(path.read_text())
        if 'policy_name' not in artifact:continue
        name=artifact['policy_name']
        require(digest(path)==manifest['frozen_models'][name]['sha256'],'Diagnostic model seal mismatch')
        artifacts[name]=artifact
    reports={}
    for name,spec in manifest['frozen_models'].items():
        penalty=spec['penalty']
        squared=[];p_squared=[];token_squared=[];ranks=[];risk_covered=[]
        optimistic=[];split=[];actions=Counter();reliability=[]
        for item in items:
            paired={a:sorted(groups[item['state_id']][a],key=lambda r:r['repeat']) for a in item['eligible']}
            values={a:[utility(r,penalty) for r in samples] for a,samples in paired.items()}
            target={a:sum(v)/len(v) for a,v in values.items()}
            oracle=oracle_diagnostics(values)
            saved=item['policies'][name];chosen=saved['action'];actions[chosen]+=1
            control_token_penalty=penalty*saved.get('overhead',{}).get('generated_tokens',0)/1024
            value=target[chosen]-control_token_penalty
            optimistic.append(oracle['same_repeat_optimistic_max']-value)
            split.append(oracle['leave_one_repeat_out_score']-value)
            predictions=saved['predictions']
            for a,prediction in predictions.items():
                squared.append((prediction['mean']-target[a])**2)
                if 'probability' in prediction:
                    probability=sum(r['correct'] for r in paired[a])/len(paired[a])
                    tokens=sum(r['cost']['generated_tokens'] for r in paired[a])/len(paired[a])
                    p_squared.append((prediction['probability']-probability)**2)
                    token_squared.append((prediction['tokens']-tokens)**2)
            for a,b in combinations(predictions,2):
                truth=target[a]-target[b];estimate=predictions[a]['mean']-predictions[b]['mean']
                if abs(truth)>1e-12:ranks.append(.5 if abs(estimate)<=1e-12 else float(truth*estimate>0))
            artifact=artifacts.get(name,{})
            if artifact.get('family')=='gain_cost_v1' and artifact.get('risk_width_scope')!='relative_success_score_penalty_not_utility_interval':
                reference=artifact['fallback']
                if reference not in predictions:reference='STOP'
                for a,prediction in predictions.items():
                    if a==reference:continue
                    residual=abs((prediction['mean']-predictions[reference]['mean'])-(target[a]-target[reference]))
                    risk_covered.append(residual<=artifact['risk_width'][a]+1e-12)
            if 'STOP' in predictions and 'probability' in predictions['STOP']:
                observed=sum(r['correct'] for r in paired['STOP'])/len(paired['STOP'])
                reliability.append((predictions['STOP']['probability'],observed))
        bins=[]
        for i in range(5):
            selected=[(p,y) for p,y in reliability if i/5<=p and (p<(i+1)/5 or (i==4 and p<=1))]
            bins.append({'probability_interval':[i/5,(i+1)/5],'questions':len(selected),
                'mean_prediction':sum(p for p,y in selected)/len(selected) if selected else None,
                'mean_observed_correctness':sum(y for p,y in selected)/len(selected) if selected else None})
        reports[name]={'penalty':penalty,'questions':len(items),'actions':dict(actions),
            'value_rmse_vs_noisy_action_means':rmse(squared),
            'correctness_probability_rmse_vs_noisy_action_means':rmse(p_squared),
            'action_generated_tokens_rmse':rmse(token_squared),
            'within_prefix_pair_order_accuracy':sum(ranks)/len(ranks) if ranks else None,
            'non_tied_target_pairs':len(ranks),
            'empirical_relative_risk_width_coverage':sum(risk_covered)/len(risk_covered) if risk_covered else None,
            'relative_coverage_observations':len(risk_covered),
            'mean_gap_to_same_repeat_optimistic_oracle':sum(optimistic)/len(optimistic),
            'mean_gap_to_leave_one_repeat_out_diagnostic':sum(split)/len(split),
            'stop_probability_reliability_fixed_bins':bins if reliability else None}
    return {'scope':__doc__,'models':reports,'diagnostic_source_sha256':digest(__file__),
        'input_sha256':{name:digest(Path(directory)/name) for name in ('manifest.json','states.jsonl','rollouts.jsonl')},
        'note':'No retraining or new test-dependent policy. Oracle and value diagnostics are descriptive, not significance tests. Relative widths are checked against relative residuals, never presented as absolute-Q coverage or population guarantees. Token utility omits common prefix because it cancels in per-question action differences; actual extra control tokens are charged.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True)
    parser.add_argument('--models',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    report=diagnose(args.input,args.models)
    Path(args.output).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'models_diagnosed':len(report['models'])}))


if __name__=='__main__':main()
