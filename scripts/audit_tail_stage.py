"""Independent raw-grade, neural-head, causal-plan and physical-cost pilot audit."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import random
import subprocess
import hashlib
import numpy as np
from scripts.audit_compare_study import digest, require
from scripts.audit_gain_study import check_grades, max_numeric_difference
from scripts.audit_joint_v2 import ledger, source_check, checkpoint_pairing
from scripts.audit_batch_study import trace_check
from scripts.audit_lora_study import model_record
from scripts.batch_tail_cost import fit
from scripts.develop_batch_tail_cost import resource_buffer
from scripts.collect_joint_v2 import requested_actions
from scripts.collect_tail_stage import contexts
from scripts.cost_latency_metrics import summarize_batches
from scripts.global_gpu_profiles import verify
from scripts.import_tail_stage import seal_paths
from scripts.lora_value_math import predict as head_predict
from scripts.measure_tail_stage import select
from scripts.semantic_features import prefix_hash
from scripts.tail_stage_design import ART, REGISTRY, OLD_MODEL, configurations, train_size
from scripts.train_tail_stage import partitions, paired_loss
from scripts.train_joint_actions_v2 import gain_radii
from scripts.verify_resource_prices import utc
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State


def audit_training(root, official, commit):
    folder = root/'training'; m = json.loads((folder/'manifest.json').read_text())
    source_check(root, m, 'collect_tail_stage.py')
    require(m['status'] == 'complete' and m['purpose'] == 'tail_stage_training', 'Incomplete training collection')
    reg = json.loads(REGISTRY.read_text()); require(m['dataset']['sha256'] == reg['cohort_sha256']['train128.jsonl'], 'Training bank changed')
    expected_ids = [r['id'] for r in read_jsonl(REGISTRY.parent/'train128.jsonl')]; random.Random(42).shuffle(expected_ids)
    require(m['dataset']['ids'] == expected_ids, 'Training question order changed')
    lock = json.loads((folder/'TRAIN_SIZE_LOCK.json').read_text())
    require(lock == json.loads(json.dumps(train_size(lock['first_training_block_seconds'], lock['remaining_seconds']))), 'Training size used non-runtime evidence')
    n = lock['questions']; new = json.loads((folder/'new-training-items.json').read_text())
    old = json.loads((ART/'old512-training-items.json').read_text())['items']
    require(digest(ART/'old512-training-items.json') == reg['old_training_sha256'] and len(old) == 512
        and len(new) == n and m['collected_question_ids'] == m['dataset']['ids'][:n], 'Changed training membership')
    items = old+new; require(len({r['question_key'] for r in items}) == len(items), 'Training overlap')
    batches = read_jsonl(folder/'resource-batches.jsonl'); queries = []; maximum_delay = 0.
    require(len(batches) == n//8*20 and m['counts'] == {'queries': n*20, 'batches': n//8*20, 'errors': 0}, 'Missing training contexts')
    for block in range(n//8):
        group = new[8*block:8*(block+1)]; ids = [r['state']['problem_id'] for r in group]; observed = {i: {} for i in ids}
        bb = batches[20*block:20*(block+1)]
        require([(b['kind'], b['target_action_id'], b['repeat']) for b in bb] == contexts(block), 'Training context order changed')
        for b in bb:
            require(b['block_index'] == block and [q['state']['problem_id'] for q in b['queries']] == ids, 'Training block differs')
            wanted = requested_actions(b['kind'], b['target_action_id'], b['repeat'], block)
            expected = []
            for q, r, a in zip(b['queries'], group, wanted):
                require(q['state'] == r['state'] and q['decision']['requested_action_id'] == a, 'Counterfactual prefixes differ')
                expected.extend(ledger(q, b['repeat'], deployment=False)); queries.append(q)
                if b['kind'] == 'uniform' and b['target_action_id'] in r['observed']:
                    observed[q['state']['problem_id']].setdefault(b['target_action_id'], []).append(q['action_record'])
            maximum_delay = max(maximum_delay, trace_check(b, expected))
            require(b['action_wall_seconds']+1e-6 >= max(q['latency_seconds'] for q in b['queries']), 'Training allocated wall excludes a query')
        for r in group:
            for a, target in r['observed'].items():
                rr = observed[r['state']['problem_id']][a]; require(len(rr) == 2, 'Missing uniform repeats')
                expected = [np.mean([z['correct'] for z in rr]), np.mean([z['cost']['generated_tokens'] for z in rr])/1024,
                    np.mean([z['cost']['input_tokens_submitted'] for z in rr])/1024]
                require(np.max(abs(np.array(target)-expected)) < 1e-12, 'Training action targets changed')
    grades = check_grades([{'state': q['state']} for q in queries], [q['action_record'] for q in queries], official, 'numeric_v2')
    report = json.loads((root/'model/TRAINING_REPORT.json').read_text())
    require(report['smoke_outcomes_used'] is False and report['hyperparameters_selected_using_smoke'] is False
        and not report['acting_reasoner_modified'] and report['loss'] == paired_loss.__doc__, 'Changed fitting design')
    trainer_sha = hashlib.sha256(subprocess.check_output(['git', 'show', commit+':scripts/train_tail_stage.py'])).hexdigest()
    require(report['source_sha256'] == trainer_sha, 'Executed paired trainer changed')
    for p, sha in report['input_sha256'].items():
        local = ART/'old512-training-items.json' if p.endswith('old512-training-items.json') else root/Path(p).relative_to('outputs/tail-stage-a')
        require(digest(local) == sha, 'Fitting input bytes changed')
    predicted = json.loads((root/'model/OOF_PREDICTIONS.json').read_text()); maximum = 0.; pmax = 0.; tmax = 0.
    for number, part in enumerate(partitions(512, n)):
        path = root/'model'/f'outer-{number}'
        model = model_record(path, [items[i]['question_key'] for i in part['fit']], 142+number, commit)
        require(model['training_loss'] == paired_loss.__doc__.strip(), 'Paired loss declaration changed')
        require(not set(model['training_questions']) & {items[i]['question_key'] for i in part['validation']}, 'Held labels fitted')
        hidden = np.load(path/'held-features.npy', allow_pickle=False)
        require(hidden.shape == (len(part['validation']), 1024) and hidden.dtype == np.float32, 'Invalid OOF features')
        for i, h in zip(part['validation'], hidden):
            pp = head_predict(model, items[i]['state'], h); saved = predicted[items[i]['state']['problem_id']]
            for a in pp:
                pmax = max(pmax, abs(pp[a]['probability']-saved[a]['probability']))
                tmax = max(tmax, *(abs(pp[a][k]-saved[a][k]) for k in ('action_tokens', 'submitted_tokens')))
    require(pmax <= 1e-6 and tmax <= .001, 'Saved OOF values do not reproduce from trained tensors')
    model = model_record(root/'model', [r['question_key'] for r in items], 142, commit)
    require(model['tail_trainer_source_sha256'] == trainer_sha and
        (root/'model/controller.json').read_bytes() == (root/'model/final/controller.json').read_bytes(), 'Final trainer/model copy changed')
    require(digest(root/'model/adapter_and_head.safetensors') == report['tensor_sha256']
        and digest(root/'model/controller.json') == report['controller_sha256'], 'Frozen final model changed')
    physical = json.loads((root/'model/resource-model.json').read_text())
    fitted = fit(batches, predicted, 'tail', True)
    maximum = max_numeric_difference(fitted['heads'], physical['heads'])
    maximum = max(maximum, max_numeric_difference(resource_buffer(batches, predicted, 'tail', True), physical['difference_error_radius_seconds']))
    maximum = max(maximum, max_numeric_difference(gain_radii(items, predicted, list(range(512, len(items)))), model['gain_error_radius']))
    require(maximum <= 1e-7 and physical['value_model_sha256'] == digest(root/'model/controller.json'), 'Resource/gain calibration differs')
    return model, physical, {'old_fit_only_questions': 512, 'new_training_questions': n, 'grades_reproduced': grades,
        'batches': len(batches), 'maximum_oof_probability_difference': pmax, 'maximum_oof_token_difference': tmax,
        'maximum_calibration_difference': maximum, 'maximum_trace_resolution_delay_seconds': maximum_delay,
        'actual_trainable_parameters': model['trainable_parameters'], 'backbone_modified': False}


def audit_measurement(root, name, models, official):
    folder = root/name; m = json.loads((folder/'manifest.json').read_text()); source_check(root, m, 'measure_tail_stage.py')
    reg = json.loads(REGISTRY.read_text()); bank = 'timing8.jsonl' if name == 'timing8' else 'smoke32.jsonl'
    require(m['status'] == 'complete' and m['dataset']['sha256'] == reg['cohort_sha256'][bank]
        and m['pilot_only'] and m['purpose'] == 'tail_stage_smoke', 'Changed complete pilot measurement')
    cells = sorted(configurations(), key=lambda c: c['configuration_id']); require(m['configurations'] == cells, 'Changed controls')
    n = 8 if name == 'timing8' else 32; ids = m['evaluated_question_ids']; require(len(ids) == n, 'Changed cohort size')
    expected_ids = [r['id'] for r in read_jsonl(REGISTRY.parent/bank)]; random.Random(42).shuffle(expected_ids)
    require(m['dataset']['ids'] == expected_ids and ids == expected_ids[:n], 'Changed registered measurement questions')
    all_batches = []; all_queries = []; difference = 0.; delay = 0.
    for cell in cells:
        d = folder/cell['name']; choices = read_jsonl(d/'states.jsonl'); batches = read_jsonl(d/'batches.jsonl')
        mapping = {(s['batch_id'], s['state_id']): s for s in choices}
        uses = cell['family'] != 'fixed'; vectors = np.load(d/'features.npy', allow_pickle=False) if uses else None
        require(len(choices) == len(mapping) == n and len(batches) == n//8, 'Lost pilot rows')
        if uses: require(vectors.shape == (n, 1024) and vectors.dtype == np.float32 and np.isfinite(vectors).all(), 'Changed causal vectors')
        for block, b in enumerate(batches):
            qs = b['queries']; states = [State.from_dict(q['state']) for q in qs]; f = b['feature_stage']
            require(b['configuration'] == cell and b['configuration_id'] == cell['configuration_id']
                and b['actual_batch_size'] == b['requested_batch_size'] == 8 and not b['fixture_only']
                and b['status'] == 'complete' and b['gpu_count'] == 1 and b['block_index'] == block
                and b['offline_grading_excluded'] and b['checkpoint_barrier_shared_with_baselines'], 'Changed physical batch')
            require([s.problem_id for s in states] == ids[8*block:8*(block+1)], 'Pilot question order changed')
            if name == 'smoke32': require(not {' '.join(s.question.split()) for s in states}&set(models['new']['training_questions']), 'Train/smoke overlap')
            require(f['gpu_forward_calls'] == int(uses) and f['wall_seconds'] >= 0, 'Feature overhead omitted')
            if uses:
                require(f['gpu_sequences'] == 8 and f['prefix_sha256'] == [prefix_hash(s) for s in states], 'Changed feature prefixes')
                embeddings = vectors[[q['decision']['feature_index'] for q in qs]]
            else:
                require(f['wall_seconds'] == 0, 'Unregistered fixed-policy feature work'); embeddings = np.zeros((8, 1024), np.float32)
            aa, budgets, values, resources, meta = select(cell, states, embeddings, models, b['prefix_stage_wall_seconds'], f['wall_seconds'])
            expected = []
            for i, q in enumerate(qs):
                saved = mapping.pop((b['batch_id'], q['state_id'])); dec = q['decision']
                require(saved['state'] == q['state'] and saved['decision'] == dec and dec['action_id'] == aa[i]
                    and dec['budget'] == budgets[i], 'Sealed decision differs')
                for wanted, actual in ((None if values is None else values[i], dec['predictions']), (resources, dec['predicted_resources']), (meta, dec['joint_metadata'])):
                    difference = max(difference, max_numeric_difference(wanted, actual))
                if uses: require(dec['feature_vector_sha256'] == hashlib.sha256(embeddings[i].tobytes()).hexdigest(), 'Changed feature bytes')
                expected.extend(ledger(q)); all_queries.append(q)
            delay = max(delay, trace_check(b, expected)); require(difference <= 1e-7, 'Causal plan does not reproduce')
            require(b['wall_seconds']+1e-6 >= max(q['latency_seconds'] for q in qs), 'Allocated GPU time omitted')
            require(abs((utc(b['completed_at_utc'])-utc(b['admitted_at_utc'])).total_seconds()-b['wall_seconds']) < .1, 'Batch wall clock differs')
            require(min(q['latency_seconds'] for q in qs)+1e-6 >= b['prefix_stage_wall_seconds']+f['wall_seconds']+b['controller_stage_wall_seconds'], 'Paid shared overhead omitted')
            all_batches.append(b)
        require(not mapping, 'Unmatched sealed choices')
    grades = check_grades([{'state': q['state']} for q in all_queries], [q['action_record'] for q in all_queries], official, 'numeric_v2')
    require(m['counts'] == {'queries': n*10, 'batches': n//8*10, 'errors': 0}, 'Pilot count mismatch')
    return all_batches, {'questions': n, 'configurations': 10, 'queries': n*10, 'grades_reproduced': grades,
        'maximum_prediction_difference': difference, 'maximum_trace_resolution_delay_seconds': delay,
        'role': 'training_timing' if n == 8 else 'fresh_small_pilot'}


def audit(root, seal, official_path):
    import pyarrow.parquet as pq
    root = Path(root); public = root.parent; reg = json.loads(REGISTRY.read_text()); commit = (public/'EXECUTED_SOURCE_COMMIT').read_text().strip()
    require(digest(official_path) == reg['official_train_parquet_sha256'], 'Official data changed')
    proof = json.loads((public/'IMPORT_FULL.json').read_text()); require(proof['choice_seal_commit'] == seal, 'Outcome import preceded the pushed seal')
    for name, sha in proof['imported_raw_sha256'].items(): require(digest(root/name) == sha, 'Imported raw bytes rewritten')
    sealed = {}
    for p in seal_paths(public):
        sha = hashlib.sha256(subprocess.check_output(['git', 'show', seal+':'+p.as_posix()])).hexdigest()
        require(sha == digest(p), 'Pre-outcome seal differs'); sealed[p.as_posix()] = sha
    official = {'train': pq.read_table(official_path).to_pylist()}; model, physical, training = audit_training(root, official, commit)
    old = json.loads((OLD_MODEL/'controller.json').read_text()); require(digest(OLD_MODEL/'controller.json') == reg['old_value_model_sha256'], 'Prior model changed')
    old['gpu_usd_per_hour'] = model['gpu_usd_per_hour']; models = {'new': model, 'cost': physical, 'old': old}
    price = json.loads((public/'ACTIVE_PRICE.json').read_text()); snap = json.loads((public/'PRICE_SNAPSHOT.json').read_text())
    require(verify(snap, price['region'], price['machine_type'], price['gpu_type'], price['zone']) == price, 'SKU rates differ')
    require(model['gpu_usd_per_hour'] == price['gpu_usd_per_hour'], 'Training/serving price differs')
    freeze = json.loads((root/'MODEL_FREEZE.json').read_text()); done = json.loads((root/'completed.json').read_text())
    execution = json.loads((root/'study-plan.json').read_text())
    allocation = json.loads((public/'FINAL_ALLOCATION.json').read_text())
    actual_seconds = math.ceil((utc(allocation['provider_stop_utc'])-utc(allocation['provider_start_utc'])).total_seconds())
    require(allocation['status'] == 'closed_gpu_stopped_archive_verified'
        and actual_seconds == allocation['rounded_allocated_seconds']
        and allocation['source_commit'] == commit == execution['source_commit']
        and allocation['archive_sha256'] == proof['archive_sha256'], 'Closed allocation/archive differs')
    total = allocation['prior_closed_planning_usd']+.6+allocation['failed_request_reserve_usd']+actual_seconds*allocation['hourly_guard_usd']/3600
    require(abs(total-allocation['closed_cumulative_conservative_planning_usd']) < 1e-9
        and total <= 60 and total-allocation['prior_closed_planning_usd'] <= 5+1e-6
        and execution['project_total_limit_usd'] == 60 and not execution['stage_b_authorized']
        and not execution['allowance_reset'] and execution['provider_deadline_epoch']-execution['provider_start_epoch'] <= 14280
        and execution['guest_deadline_epoch'] <= execution['provider_deadline_epoch']-600, 'Cumulative USD5/60/deadline guard differs')
    require((root/'exit_code.txt').read_text().strip() == '0' and done['status'] == 'complete'
        and done['fresh_smoke_questions'] == 32 and not done['stage_b_started'], 'Pilot did not finish completely')
    require(freeze['any_fresh_smoke_generation_started'] is False and freeze['sha256'] == done['frozen_model_sha256']
        and all(digest(root/'model'/name) == sha for name, sha in freeze['sha256'].items()), 'Freeze changed')
    timing_batches, timing = audit_measurement(root, 'timing8', models, official)
    batches, test = audit_measurement(root, 'smoke32', models, official)
    lock = json.loads((root/'SMOKE_SIZE_LOCK.json').read_text())
    measured_timing = json.loads((root/'timing8/manifest.json').read_text())['wall_s']
    require(lock['fresh_questions'] == 32 and abs(lock['estimated_seconds']-(1.25*measured_timing*4+300)) < 1e-8
        and lock['estimated_seconds'] <= lock['remaining_seconds']-300, 'Smoke lock used non-time evidence')
    require(utc(freeze['frozen_at_utc']) < utc(json.loads((root/'timing8/manifest.json').read_text())['started_at_utc']), 'Post-measurement fitting')
    require(utc(done['finished_at_utc']).timestamp() <= execution['guest_deadline_epoch'], 'Pilot finished outside the protected guest interval')
    summary = summarize_batches(batches, price['gpu_usd_per_hour'], price['cpu_memory_usd_per_hour'])
    return {'status': 'passed', 'fixture_only': False, 'raw_files_rewritten': False, 'source_sha256': digest(__file__),
        'training': training, 'timing': timing, 'test': test, 'price': price, 'summary': summary,
        'closed_allocation_sha256':digest(public/'FINAL_ALLOCATION.json'),
        'primary_configuration': reg['primary'], 'primary_baseline': reg['baseline'],
        'secondary_baselines': [c['configuration_id'] for c in configurations() if c['family'] == 'lora_old'],
        'checkpoint_pairing': checkpoint_pairing(batches, reg['primary'], reg['baseline']),
        'choice_seal_commit': seal, 'sealed_files': sealed, 'scope': 'Thirty-two-question training/calibration pilot, not final paper confirmation; no cross-cohort pooling or paper-baseline superiority claim.'}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ('root', 'choice-seal', 'official', 'output'): p.add_argument('--'+name, required=True)
    a = p.parse_args(); r = audit(a.root, a.choice_seal, a.official)
    Path(a.output).write_text(json.dumps(r, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'status': r['status'], 'training': r['training'], 'test': r['test']}))
