"""Fit contrast residuals on new paired data; upstream LoRA and solver stay frozen."""
import argparse, json, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from scripts.audit_compare_study import digest, require
from scripts.advantage_design import ENCODER, PRICES
from scripts.advantage_head import budget_accuracy
from scripts.advantage_models import KINDS, fit, predict
from scripts.advantage_policy import plan
from scripts.collect_advantage import Features
from scripts.joint_confidence_value_v3 import predict as prior_predict
from scripts.restart_risk_policy import calibrate, train_resources
from scripts.train_restart_risk import cached
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State


def prior_values(items, hidden):
    base = json.loads((ENCODER/'controller.json').read_text()); cost = json.loads((ENCODER/'resource-model.json').read_text())
    return calibrate([prior_predict(base, r['state'], h) for r, h in zip(items, hidden)], cost['probability_calibration'])


def train(package, output, deadline):
    package, output = Path(package), Path(output); output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((package/'manifest.json').read_text()); require(manifest['status'] == 'complete', 'Incomplete fitting data')
    old = cached(); new = json.loads((package/'new-training-items.json').read_text()); items = old+new; n = len(new)
    require(len(old) == 640 and n in (128, 192, 256) and len({r['question_key'] for r in items}) == len(items), 'Changed fitting lineage')
    started = time.perf_counter(); started_at = datetime.now(timezone.utc).isoformat(); extractor = Features(); hidden = []
    for offset in range(0, 640, 8):
        h, _ = extractor.extract([State.from_dict(r['state']) for r in old[offset:offset+8]])
        hidden.extend(h.copy())
    old_hidden = np.asarray(hidden, np.float32); np.save(output/'old-features.npy', old_hidden, allow_pickle=False)
    new_hidden = np.load(package/'features.npy', allow_pickle=False)
    require(new_hidden.shape == (n, 1024), 'Wrong exact-prefix features')
    hidden_all=np.r_[old_hidden, new_hidden]
    priors = prior_values(items, hidden_all); del extractor
    batches = read_jsonl('artifacts/batch-tail-stage-a-20261111/run/training/resource-batches.jsonl')
    old_blocks = 1+max(b['block_index'] for b in batches)
    batches += [{**b, 'block_index': b['block_index']+old_blocks} for b in read_jsonl(package/'resource-batches.jsonl')]
    all_summaries = []; outputs = {}
    ref = np.mean([r['observed'].get('CONTINUE512', r['observed']['STOP'])[0] for r in new])
    ref_tokens = np.mean([len(r['state']['reasoning'])+1024*r['observed'].get('CONTINUE512', r['observed']['STOP'])[1] for r in new])
    for kind in KINDS:
        require(time.time() < deadline, 'Protected head fitting deadline')
        folder = output/kind; folder.mkdir(); predictions = {}; folds = []
        for fold in range(4):
            held = [640+i for i in range(n) if (i//8)%4 == fold]
            ids = list(range(640))+[640+i for i in range(n) if (i//8)%4 != fold]
            model = fit([items[i] for i in ids], [priors[i] for i in ids], kind, hidden=hidden_all[ids])
            values = predict(model, [items[i]['state'] for i in held], [priors[i] for i in held], hidden=hidden_all[held])
            for i, v in zip(held, values): predictions[items[i]['state']['problem_id']] = v
            (folder/f'fold-{fold}.json').write_text(json.dumps(model)+'\n')
            folds.append(dict(fitting_question_ids=[items[i]['state']['problem_id'] for i in ids], held_question_ids=[items[i]['state']['problem_id'] for i in held]))
        model = fit(items, priors, kind, hidden=hidden_all); values_old = predict(model, [r['state'] for r in old], priors[:640], hidden=hidden_all[:640])
        predictions.update({r['state']['problem_id']: v for r, v in zip(old, values_old)})
        cost = train_resources(batches, predictions); rows = []
        for price in PRICES:
            grades = []; tokens = []; resources = []; actions = []
            for block in range(n//8):
                group = new[8*block:8*(block+1)]; states = [State.from_dict(r['state']) for r in group]
                evidence = next(b for b in batches if b['block_index'] == old_blocks+block)
                aa, rr, _ = plan([predictions[s.problem_id] for s in states], states, cost, price,
                    prefix_seconds=evidence['prefix_wall_seconds'], feature_seconds=evidence['feature_stage']['wall_seconds'])
                actions += aa; resources.append([rr['batch_seconds'], rr['mean_latency_seconds']])
                grades += [r['observed'][a][0] for r, a in zip(group, aa)]
                tokens += [len(r['state']['reasoning'])+1024*r['observed'][a][1] for r, a in zip(group, aa)]
            row = dict(kind=kind, price=price, mc_accuracy=float(np.mean(grades)), mc_full_generated_tokens=float(np.mean(tokens)),
                predicted_wall_seconds=float(np.mean(resources, 0)[0]), predicted_mean_latency_seconds=float(np.mean(resources, 0)[1]), actions=actions)
            rows.append(row)
        # Validation uses new questions excluded from both the frozen encoder's
        # fitting set and each contrast head's fit. Physical model calibration is
        # training-side, not a whole-pipeline nested performance estimate.
        xx=np.array([r['mc_full_generated_tokens'] for r in rows]); yy=np.array([r['mc_accuracy'] for r in rows])
        raw_scores=[budget_accuracy(xx, yy, ref_tokens*q) for q in (.6, .8, 1., 1.2)]
        scores=[s if np.isfinite(s) else None for s in raw_scores]
        area=float(np.mean([s if s is not None else 0. for s in scores]))
        summary=dict(kind=kind, new_question_oof_token_frontier_score=area, cap_accuracies=scores, operating_points=rows)
        all_summaries.append(summary); outputs[kind]=(model, cost, predictions)
        for name, value in [('head.json', model), ('resource-model.json', cost), ('OOF_PREDICTIONS.json', predictions), ('FOLDS.json', folds)]:
            (folder/name).write_text(json.dumps(value, allow_nan=False)+'\n')
        print(json.dumps(dict(fit_complete=kind, oof_frontier_score=area)), flush=True)
    chosen=max(all_summaries, key=lambda r:(r['new_question_oof_token_frontier_score'], -KINDS.index(r['kind'])))
    rows=[r for r in chosen['operating_points'] if r['price']>0]; eligible=[r for r in rows if r['mc_accuracy']>=ref-1e-12]
    primary=min(eligible or rows, key=lambda r: (0 if eligible else -r['mc_accuracy'], r['predicted_wall_seconds']+r['predicted_mean_latency_seconds'], r['price']))
    model, cost, predictions=outputs[chosen['kind']]
    report=dict(status='complete', upstream_encoder_sha256=digest(ENCODER/'controller.json'), upstream_weights_sha256=digest(ENCODER/'adapter_and_head.safetensors'),
        solver_modified=False, upstream_encoder_modified=False, new_training_questions=n, old_fitting_questions=640,
        primary_kind=chosen['kind'], primary_price=primary['price'], primary_configuration='Qwen/Qwen3-0.6B::AdvantageVoC_price_'+f"{primary['price']:g}"+'_batch_8',
        new_reference_mc_accuracy=float(ref), new_reference_mc_full_tokens=float(ref_tokens), all_models=all_summaries,
        fresh_outcomes_used=False, source_sha256=digest(__file__), head_source_sha256=digest('scripts/advantage_head.py'), wall_seconds=time.perf_counter()-started,
        model_kinds=list(KINDS), phase_source_commit=Path('SOURCE_COMMIT').read_text().strip(), started_at_utc=started_at,
        supporting_source_sha256={name:digest('scripts/'+name) for name in ('advantage_models.py','semantic_advantage_head.py','advantage_policy.py')},
        input_sha256={str(p):digest(p) for p in (package/'manifest.json', package/'new-training-items.json', package/'features.npy', package/'resource-batches.jsonl')},
        scope='Head and price selection on new-question OOF paired training outcomes. Frozen encoder was fitted only on old640. Resource calibration/selection not whole-pipeline nested confirmation.')
    for name,value in [('head.json', model), ('resource-model.json', cost), ('PRIMARY_LOCK.json', report)]:
        (output/name).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    (output/'PRIOR_VALUES.json').write_text(json.dumps(priors)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('package','output'):p.add_argument('--'+k, required=True)
    p.add_argument('--deadline', type=float, required=True); a=p.parse_args()
    r=train(a.package,a.output,a.deadline); print(json.dumps({'complete':r['primary_configuration']}))
