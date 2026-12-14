"""Pre-unblinding training-only ablations and outcome-blind choice sealing.

These supplementary ablations do not change the 24 online policy points.
Token comparisons reuse paired outcomes. Local CPU dispatch timing must never
be substituted for the VM-measured deployment-latency curve.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import platform

from scripts.audit_compare_study import digest
from voc_controller.gain_model import fit_heads, calibrate, policy_metrics, GainCostController
from voc_controller.pipeline import new_output, write_json
from voc_controller.seal import seal_choices
from voc_controller.train_gain import ALPHAS, RISKS, load_training


def fit_ablations(training, original_model, output):
    rows,manifests,hashes=load_training([training])
    original=json.loads(Path(original_model).read_text())
    if original['input_sha256']!=hashes:
        raise ValueError('Ablation does not use exactly the sealed training source')
    base={k:copy.deepcopy(v) for k,v in original.items() if k not in
          ('encoder','heads','risk_width','fallback','hyperparameters','selection','policy_name')}
    destination=new_output(output);files={}
    for name,families,removed in (('CountsOnly',('counts',),()),('NoVerify',('counts','text'),('VERIFY',))):
        items=[{**r,'eligible':[a for a in r['eligible'] if a not in removed],
                'observed':{a:v for a,v in r['observed'].items() if a not in removed}} for r in rows]
        validation=[r for r in items if r['partition']=='validation']
        ranked=[]
        for family in families:
            for alpha in ALPHAS:
                candidate={**copy.deepcopy(base),**fit_heads(items,family,alpha),
                           'hyperparameters':{'family':family,'ridge_alpha':alpha}}
                for risk in RISKS:
                    artifact=calibrate(copy.deepcopy(candidate),validation,.1,risk)
                    metrics=policy_metrics(GainCostController(artifact),validation)
                    ranked.append((metrics['utility'],-metrics['action_tokens'],risk,artifact,metrics))
        winner=max(ranked,key=lambda r:r[:3]);artifact=winner[3]
        artifact.update(policy_name=f'Ablation_{name}_lambda_0.1',
            trained_actions=[a for a in original['trained_actions'] if a not in removed],
            ablation={'name':name,'removed_actions':list(removed),'feature_families':list(families),
                      'raw_source_identical':True,'unused_labels_are_not_claimed_as_actual_GPU_savings':True},
            selection={'validation_metrics':winner[4],'criterion':'Same utility/token/risk tie breaks; restricted ablation grid',
                       'test_outcomes_used':False})
        if removed and ('VERIFY' in artifact['heads'] or artifact['fallback']=='VERIFY'):
            raise ValueError('Verification ablation retained an active Verify head')
        path=destination/(name+'.json');write_json(path,artifact);files[path.name]=digest(path)
    registry={'models':files,'original_model_sha256':digest(original_model),'input_sha256':hashes,
              'training_questions':sum(r['partition']=='train' for r in rows),
              'calibration_questions':len(validation),'test_outcomes_used':False,
              'analysis_role':'Supplementary pre-unblinding ablations; not new primary policies',
              'source_sha256':digest(__file__)}
    write_json(destination/'registry.json',registry)
    return registry


def seal_ablation(comparison, model, output):
    artifact=json.loads(Path(model).read_text())
    if not artifact.get('policy_name','').startswith('Ablation_'):
        raise ValueError('Expected a preregistered ablation artifact')
    # Existing strict helper reads only manifest/states, validates model/budget/
    # train-test separation and exact state identity, never rollout or summary.
    metadata=seal_choices(comparison,model,output)
    metadata.update(name=artifact['policy_name'],analysis_role='Supplementary sealed offline token replay',
                    timing_note='Controller dispatch measured on local analysis CPU: '+platform.platform()+'. Not comparable to VM deployment latency; do not plot as measured VM latency.',
                    wrapper_source_sha256=digest(__file__),test_outcomes_read=False)
    write_json(Path(output)/'manifest.json',metadata)
    return metadata


def main():
    parser=argparse.ArgumentParser(description=__doc__);commands=parser.add_subparsers(dest='command',required=True)
    fit=commands.add_parser('fit');fit.add_argument('--training',required=True);fit.add_argument('--original-model',required=True);fit.add_argument('--output',required=True)
    seal=commands.add_parser('seal');seal.add_argument('--comparison',required=True);seal.add_argument('--model',required=True);seal.add_argument('--output',required=True)
    args=parser.parse_args()
    report=(fit_ablations(args.training,args.original_model,args.output) if args.command=='fit'
            else seal_ablation(args.comparison,args.model,args.output))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
