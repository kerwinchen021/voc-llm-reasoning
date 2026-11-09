"""Train and select a predeclared controller suite on fit/calibration questions only."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import time

from .gain_model import GainCostController, calibrate, fit_heads, policy_metrics
from .model import fit
from .pipeline import new_output, read_jsonl, targets, write_json
from .state import ACTIONS, State

PENALTIES = (0., .05, .1, .2, .4, .8)
ALPHAS = (.1, 1., 10., 100.)
RISKS = (0., .25, 1.)


def load_training(sources):
    combined, manifests, hashes = [], [], {}
    seen = set()
    for number, source in enumerate(sources):
        directory = Path(source)
        items, manifest = targets(directory, 0., 0.)
        rows = read_jsonl(directory/'rollouts.jsonl')
        groups = {}
        for row in rows:
            groups.setdefault((row['state_id'], row['action']), []).append(row)
        for item in items:
            key = ' '.join(item['state']['question'].split())
            if key in seen:
                raise ValueError('Duplicate training question across sources')
            seen.add(key)
            observed = {}
            for action in item['eligible']:
                samples = groups[(item['state_id'], action)]
                observed[action] = [sum(r['correct'] for r in samples)/len(samples),
                                    sum(r['cost']['generated_tokens'] for r in samples)/len(samples)/1024,
                                    len(samples)]
            combined.append({**item, 'observed': observed})
        if manifests:
            for key in ('model_id', 'resolved_revision', 'chat_template_sha256', 'dtype'):
                if manifest['model'].get(key) != manifests[0]['model'].get(key):
                    raise ValueError('Training sources use different frozen LLMs')
            for key in ('sampling', 'answer_budget'):
                if manifest['run_config'][key] != manifests[0]['run_config'][key]:
                    raise ValueError('Training sources use different generation protocols')
            for key in ('actions', 'checkpoints', 'remaining_budgets', 'step_tokens'):
                if manifest['settings'][key] != manifests[0]['settings'][key]:
                    raise ValueError('Training intervention mismatch')
            if manifest.get('verification_protocol', 1) != manifests[0].get('verification_protocol', 1):
                raise ValueError('Training verification mismatch')
        manifests.append(manifest)
        hashes.update({f'source{number}:{name}': hashlib.sha256((directory/name).read_bytes()).hexdigest()
                       for name in ('manifest.json', 'states.jsonl', 'rollouts.jsonl')})
    return combined, manifests, hashes


def train_suite(sources, output):
    started = time.perf_counter()
    items, manifests, hashes = load_training(sources)
    fitting = [r for r in items if r['partition'] == 'train']
    validation = [r for r in items if r['partition'] == 'validation']
    if len(fitting) < 8 or len(validation) < 4:
        raise ValueError('Insufficient independent fitting/calibration questions')
    destination = new_output(output)
    base = {'schema_version': 2, 'fixture_only': all(m['fixture_only'] for m in manifests),
            'seconds_weight': 0., 'feature_names': [],
            'training_questions': sorted(' '.join(r['state']['question'].split()) for r in fitting),
            'validation_questions': sorted(' '.join(r['state']['question'].split()) for r in validation),
            'collection_manifest': manifests[-1],
            'collection_manifest_role': 'Inference-protocol reference only; complete training membership is training_sources.',
            'training_sources': manifests, 'input_sha256': hashes,
            'trained_actions': list(ACTIONS), 'seed': 42,
            'uncertainty_note': 'Calibration-relative empirical risk penalty, not a coverage or noninferiority guarantee.'}
    candidates, selection, model_files = [], [], []
    for family in ('counts', 'text'):
        for alpha in ALPHAS:
            candidate = {**base, **fit_heads(items, family, alpha),
                         'hyperparameters': {'family': family, 'ridge_alpha': alpha}}
            candidates.append(candidate)
    for penalty in PENALTIES:
        ranked = []
        for candidate in candidates:
            for risk in RISKS:
                artifact = calibrate(copy.deepcopy(candidate), validation, penalty, risk)
                metrics = policy_metrics(GainCostController(artifact), validation)
                ranked.append((metrics['utility'], -metrics['action_tokens'], risk, artifact, metrics))
                selection.append({'family': candidate['encoder']['family'],
                                  'alpha': candidate['hyperparameters']['ridge_alpha'],
                                  'penalty': penalty, 'risk_multiplier': risk, **metrics})
        # Ties prefer lower deployment tokens, then larger risk penalty. Stable
        # iteration breaks remaining ties without consulting test outcomes.
        winner = max(ranked, key=lambda r: r[:3])
        artifact = winner[3]
        artifact['policy_name'] = f'VoC_GainCost_lambda_{penalty:g}'
        artifact['selection'] = {'validation_metrics': winner[4], 'criterion': 'Highest calibration mean utility; token/risk tie breaks',
                                 'grid': {'alpha': ALPHAS, 'risk': RISKS, 'feature_family': ['counts', 'text']}}
        name = f'gain-cost-{penalty:g}.json'
        write_json(destination/name, artifact)
        model_files.append(name)
    # STOP-correctness model is selected using STOP Brier loss only. All other
    # action heads are removed from the confidence policy artifact.
    def brier(candidate):
        model = GainCostController(candidate)
        return sum((model.predictions(State.from_dict(r['state']), ['STOP'])['STOP']['probability']-
                    r['observed']['STOP'][0])**2 for r in validation)/len(validation)
    confidence_base = min(candidates, key=brier)
    for penalty in (0., .1, .8):
        options = []
        for threshold in (-1., .25, .5, .65, .75, .85, .95, 2.):
            artifact = {**copy.deepcopy(confidence_base), 'family': 'confidence_v1', 'penalty': penalty,
                        'heads': {'STOP': copy.deepcopy(confidence_base['heads']['STOP'])},
                        'trained_actions': ['STOP', 'CONTINUE'], 'threshold': threshold,
                        'policy_name': f'Confidence_lambda_{penalty:g}'}
            metrics = policy_metrics(GainCostController(artifact), validation)
            options.append((metrics['utility'], -metrics['action_tokens'], artifact, metrics))
        winner = max(options, key=lambda r: r[:2])
        winner[2]['selection'] = {'stop_brier': brier(confidence_base), 'validation_metrics': winner[3],
                                  'threshold_grid': [-1., .25, .5, .65, .75, .85, .95, 2.],
                                  'note': 'Learned prefix confidence, not native LLM token entropy.'}
        name = f'confidence-{penalty:g}.json'
        write_json(destination/name, winner[2])
        model_files.append(name)
    # Same-data legacy regression/ranking baseline isolates data quantity from
    # the new controller design. These remain the original conservative rule.
    for penalty in (0., .1, .8):
        legacy = []
        for source in sources:
            legacy.extend(targets(source, penalty, 0.)[0])
        model, metrics = fit(legacy, penalty=penalty, fixture_only=base['fixture_only'])
        model.artifact.update(collection_manifest=manifests[-1], training_sources=manifests,
                              input_sha256=hashes, policy_name=f'LegacyNewData_lambda_{penalty:g}')
        name = f'legacy-newdata-{penalty:g}.json'
        write_json(destination/name, model.artifact)
        model_files.append(name)
    registry = {'training_questions': len(fitting), 'calibration_questions': len(validation),
                'total_unique_questions': len(items), 'cpu_fit_wall_s': time.perf_counter()-started,
                'models': {name: hashlib.sha256((destination/name).read_bytes()).hexdigest() for name in model_files},
                'model_paths': model_files, 'input_sha256': hashes,
                'selection_grid': selection, 'test_outcomes_used': False,
                'note': 'All fitting and model/threshold selection use training and calibration only.'}
    write_json(destination/'registry.json', registry)
    return registry
