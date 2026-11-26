"""Exploratory controls separating Q corrections from a cheap-action prior.

These are expectations on independently sampled action outcomes, not additional
online deployments. Their definitions are recorded in SUPPLEMENTAL_ANALYSIS-v3.
"""
from collections import defaultdict
import argparse
import json
from pathlib import Path

import numpy as np

from stochastic_voc.data import digest
from stochastic_voc.metrics import scalar_cluster_ci
from stochastic_voc.reference_analysis import build_state, paired_intervals
from voc_controller.pipeline import read_jsonl, write_json


def decomposition(predicted, reference, probabilities, greedy):
    """Exact finite-reference identity; selected-action bias alone is insufficient."""
    q, v, p = (np.asarray(x, dtype=float) for x in (predicted,reference,probabilities))
    if q.shape != v.shape or p.shape != q.shape or not np.isclose(p.sum(),1):
        raise ValueError('Incompatible action vectors')
    e = q-v
    sacrifice = float(p @ (q[greedy]-q))
    relative_error_correction = float(p @ (e[greedy]-e))
    gain = float(p @ v-v[greedy])
    if not np.isclose(gain,relative_error_correction-sacrifice,atol=1e-10):
        raise AssertionError('Mechanism decomposition failed')
    return dict(estimated_value_sacrifice=sacrifice,
                relative_error_correction=relative_error_correction,
                independent_utility_gain=gain)


def bootstrap_thompson_distribution(heads, allowed):
    """Exact mixture of greedy decisions under uniformly sampled frozen heads."""
    if not heads or not allowed:
        raise ValueError('Nonempty heads and feasible action set required')
    probabilities={a:0. for a in allowed}
    for head in heads:
        if set(head)!=set(allowed) or any(not np.isfinite(head[a]) for a in allowed):
            raise ValueError('Every bootstrap head must score all feasible actions')
        probabilities[max(allowed,key=lambda a:head[a])]+=1/len(heads)
    return np.asarray([probabilities[a] for a in allowed])


def analyze(reference, checkpoint, selection):
    root=Path(reference)
    manifest=json.loads((root/'manifest.json').read_text())
    if manifest['status']!='complete' or manifest['errors']:
        raise ValueError('Complete independent data required')
    assert digest(checkpoint)==manifest['checkpoint_sha256']
    spec=json.loads(Path(selection).read_text())
    assert digest(selection)==manifest['plan']['selection_sha256']
    model=json.loads(Path(checkpoint).read_text())
    prior=spec['reference_prior']['probabilities']
    grouped=defaultdict(list)
    for row in read_jsonl(root/'rollouts.jsonl'):grouped[row['state_id']].append(row)
    states=[build_state(i,grouped[i['state_id']],model['penalty'],model['seconds_weight'],manifest['plan']['repeats'])
            for i in read_jsonl(root/'states.jsonl')]
    results=[]
    for s in states:
        allowed=s['allowed']; g=allowed.index(s['choices']['greedy']['action']); y=s['tensor']
        p=np.asarray([s['choices']['reference_c2']['probabilities'][a] for a in allowed])
        p0=np.asarray([prior[a] for a in allowed]);p0/=p0.sum()
        stop=np.asarray([float(a=='STOP') for a in allowed])
        assert stop.sum()==1
        weights={'greedy':np.eye(len(allowed))[g], 'reference_c2':p,
                 'training_prior_only':p0, 'always_stop':stop,
                 'reference_mode':np.eye(len(allowed))[int(np.argmax(p))],
                 'bootstrap_thompson':bootstrap_thompson_distribution(s['reliability']['member_predictions'],allowed)}
        values={name:np.einsum('a,arm->rm',probs,y) for name,probs in weights.items()}
        identity=decomposition(s['predicted_q'],s['q_reference'],p,g)
        results.append(dict(state=s,values=values,decomposition=identity))
    subsets={'all':results}
    for d in sorted({r['state']['dataset'] for r in results}):
        subsets['dataset:'+d]=[r for r in results if r['state']['dataset']==d]
    for key,cut in manifest['plan']['subgroup_thresholds'].items():
        for low in (True,False):
            subsets[key+(':low' if low else ':high')]=[r for r in results
                if not r['state']['reliability']['singleton'] and
                (r['state']['reliability'][key]<=cut)==low]
    out=dict(status='exploratory_independent_reference_analysis', subgroups={},
             analysis_plan_sha256=digest('research/stochastic_voc/SUPPLEMENTAL_ANALYSIS-v3.json'),
             reference_manifest_sha256=digest(root/'manifest.json'),code_sha256=digest(__file__),
             limitations=[
                 'Additional controls were defined after collection began and before reference outcome analysis.',
                 'They were not among the eleven preregistered online policy deployments.',
                 'Expected counterfactual values integrate all feasible actions; no policy or parameter is selected here.',
                 'The prior is a smoothed training greedy-action frequency, not logged behavior propensity.',
                 'The decomposition is an elementary accounting identity, not a new theorem or causal attribution.',
                 'Uniform bootstrap-head sampling is approximate Thompson sampling, not an exact or calibrated posterior.',
                 'A positive selected-value bias does not by itself imply stochasticity will help.'])
    contrasts=[('reference_c2','greedy'),('training_prior_only','greedy'),('always_stop','greedy'),
               ('reference_c2','training_prior_only'),('reference_c2','always_stop'),
               ('reference_mode','greedy'),('reference_c2','reference_mode'),
               ('bootstrap_thompson','greedy'),('reference_c2','bootstrap_thompson')]
    for label,subset in subsets.items():
        if not subset:
            out['subgroups'][label]={'questions':0};continue
        result=dict(questions=len(subset),contrasts={},decomposition={},policies={})
        for name in subset[0]['values']:
            point=np.mean([r['values'][name].mean(0) for r in subset],axis=0)
            result['policies'][name]=dict(expected_accuracy=float(point[0]),
                expected_full_generated_tokens=float(point[1]),expected_utility=float(point[2]))
        for left,right in contrasts:
            result['contrasts'][left+'__vs__'+right]=paired_intervals([r['values'][left]-r['values'][right] for r in subset])
        for key in results[0]['decomposition']:
            result['decomposition'][key]=scalar_cluster_ci([r['decomposition'][key] for r in subset])
        out['subgroups'][label]=result
    write_json(root/'mechanism_summary.json',out)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reference',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--selection',required=True)
    a=p.parse_args();r=analyze(a.reference,a.checkpoint,a.selection)
    print(json.dumps(r['subgroups']['all']))
