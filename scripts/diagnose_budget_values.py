"""Read-only, descriptive value diagnostics; never select or tune a test policy.

Two-repeat differences are noisy targets. The same-sample oracle is optimistic;
leave-one-repeat-out selection is evaluated on the other saved repeat and can
be worse than a fixed policy. Neither oracle is a deployable baseline.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.analyze_budget_trial import PRIMARY,SECONDARY,PRICE,interval,secondary_overlay
from scripts.audit_compare_study import digest,require
from voc_controller.pipeline import read_jsonl

EDGES=np.array([-1.,-.5,-.2,0.,.2,.5,1.000001])


def ranking_question(paired,predictions):
    """Macro within-prefix utility ordering; no pooling correlated pairs as trials."""
    budgets=sorted(paired);observed={};estimated={}
    for b,rows in paired.items():
        observed[b]=sum(float(r['correct'])-PRICE*r['cost']['generated_tokens']/1024 for r in rows)/len(rows)
        value=predictions[str(b)]
        estimated[b]=value['delta_correctness']-PRICE*value['delta_tokens']/1024
    correct=0;informative=0
    for i,b in enumerate(budgets):
        for other in budgets[i+1:]:
            actual=observed[b]-observed[other]
            if abs(actual)<=1e-12:continue
            informative+=1
            correct+=int(np.sign(estimated[b]-estimated[other])==np.sign(actual))
    return {'informative_pairs':informative,'correct_pairs':correct,
            'agreement':correct/informative if informative else None}


def oracle_question(paired,prefix_tokens):
    budgets=sorted(paired)
    require(all(len(rows)==2 and {r['repeat'] for r in rows}=={0,1} for rows in paired.values()),
            'Oracle requires two complete independent saved repeats')
    table={b:sorted(rows,key=lambda r:r['repeat']) for b,rows in paired.items()}
    def value(row):return float(row['correct'])-PRICE*(prefix_tokens+row['cost']['generated_tokens'])/1024
    means={b:sum(value(r) for r in table[b])/2 for b in budgets}
    optimistic=max(means.values());held=[];selected=[]
    for repeat in range(2):
        b=max(budgets,key=lambda k:(value(table[k][1-repeat]),-k))
        held.append(value(table[b][repeat]));selected.append(b)
    return {'optimistic_same_sample_mean_utility':optimistic,
            'leave_one_repeat_out_utility':sum(held)/2,'leave_one_repeat_out_budgets':selected}


def diagnose(root,audit_path,samples=20000,secondary_audit_path=None):
    root=Path(root);audit=json.loads(Path(audit_path).read_text())
    require(audit['status']=='passed','Require official-gold and frozen-decision audit')
    for name,sha in audit['test']['sha256'].items():require(digest(root/'evaluation'/name)==sha,'Audited files changed')
    items=read_jsonl(root/'evaluation/states.jsonl');secondary_seal=None
    if secondary_audit_path:items,secondary_seal=secondary_overlay(root,secondary_audit_path,items)
    items=sorted(items,key=lambda r:r['state']['question'])
    policy_name=SECONDARY if secondary_audit_path else PRIMARY
    raw=read_jsonl(root/'evaluation/rollouts.jsonl');grouped={}
    for row in raw:grouped.setdefault(row['state_id'],{}).setdefault(row['budget'],[]).append(row)
    values={};oracle=[];primary=[];rankings=[]
    for item in items:
        paired=grouped[item['state_id']];base=paired[0];policy=item['policies'][policy_name]
        rankings.append(ranking_question(paired,policy['predictions']))
        reference_success=sum(r['correct'] for r in base)/2
        reference_tokens=sum(r['cost']['generated_tokens'] for r in base)/2
        for b,rows in paired.items():
            if b==0:continue
            pred=policy['predictions'][str(b)]
            values.setdefault(b,[]).append({'predicted_delta_correctness':pred['delta_correctness'],
                'observed_delta_correctness':sum(r['correct'] for r in rows)/2-reference_success,
                'predicted_delta_tokens':pred['delta_tokens'],
                'observed_delta_tokens':sum(r['cost']['generated_tokens'] for r in rows)/2-reference_tokens})
        prefix=len(item['state']['reasoning']);oracle.append(oracle_question(paired,prefix))
        selected=paired[policy['budget']]
        primary.append(sum(float(r['correct'])-PRICE*(prefix+r['cost']['generated_tokens'])/1024 for r in selected)/2)
    calibration={}
    for budget,records in values.items():
        pred=np.array([r['predicted_delta_correctness'] for r in records]);obs=np.array([r['observed_delta_correctness'] for r in records])
        pt=np.array([r['predicted_delta_tokens'] for r in records]);ot=np.array([r['observed_delta_tokens'] for r in records])
        bins=[]
        for left,right in zip(EDGES[:-1],EDGES[1:]):
            mask=(pred>=left)&(pred<right)
            bins.append({'left':float(left),'right':min(1.,float(right)),'questions':int(mask.sum()),
                'mean_predicted_delta':float(pred[mask].mean()) if mask.any() else None,
                'mean_observed_delta':float(obs[mask].mean()) if mask.any() else None})
        informative=obs!=0
        calibration[str(budget)]={'questions':len(records),'mean_predicted_delta':float(pred.mean()),
            'mean_observed_delta':float(obs.mean()),'delta_correctness_mse':float(np.mean((pred-obs)**2)),
            'delta_token_mae':float(np.mean(np.abs(pt-ot))),
            'nonzero_observed_contrasts':int(informative.sum()),
            'sign_agreement_among_nonzero':float(np.mean(np.sign(pred[informative])==np.sign(obs[informative]))) if informative.any() else None,
            'fixed_bins':bins}
    n=len(items);weights=np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=samples)/n
    diagnostics={}
    for metric in ('optimistic_same_sample_mean_utility','leave_one_repeat_out_utility'):
        differences=np.array([r[metric] for r in oracle])-primary
        diagnostics[metric]={'mean_utility':float(np.mean([r[metric] for r in oracle])),
            ('difference_vs_prespecified_secondary' if secondary_audit_path else 'difference_vs_prespecified_primary'):float(differences.mean()),
            ('difference_vs_secondary_bootstrap_95' if secondary_audit_path else 'difference_vs_primary_bootstrap_95'):interval(weights@differences)}
    return {'role':'descriptive follow-up diagnostics; no model selection or replacement endpoint',
        'questions':n,'calibration':calibration,'oracle':diagnostics,'primary_policy':PRIMARY,
        'diagnosed_policy':policy_name,'secondary_choice_seal':secondary_seal,
        'secondary_diagnostic':bool(secondary_audit_path),
        'within_prefix_utility_ranking':{
            'questions_with_informative_pairs':sum(r['agreement'] is not None for r in rankings),
            'informative_pairs':sum(r['informative_pairs'] for r in rankings),
            'macro_question_agreement':float(np.mean([r['agreement'] for r in rankings if r['agreement'] is not None]))
                if any(r['agreement'] is not None for r in rankings) else None,
            'note':'Raw gain-minus-token-cost scores at price.1; excludes observed ties, averages within question first. No independent-pair binomial inference.'},
        'evaluation_price':PRICE,'calibration_warning':'Two-repeat observed contrasts are noisy, not exact conditional values or confidence coverage.',
        'numpy_version':np.__version__,
        'oracle_warning':__doc__,'audit_sha256':digest(audit_path),'source_sha256':digest(__file__)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('study','audit','output'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--secondary-choice-audit')
    args=parser.parse_args();report=diagnose(args.study,args.audit,secondary_audit_path=args.secondary_choice_audit)
    with Path(args.output).open('x') as handle:handle.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'questions':report['questions'],'role':report['role']}))


if __name__=='__main__':main()
