"""Runtime-sized new paired training outcomes and mixed batch contexts."""
from __future__ import annotations
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import time
import numpy as np
from scripts.audit_compare_study import digest, require
from scripts.collect_joint_v2 import action_results, requested_actions
from scripts.continuous_backend import ContinuousBackend
from scripts.joint_actions_v2 import ACTION_IDS, REFERENCE, SPECS, available
from scripts.measure_batch_voc import prefixes
from scripts.tail_stage_design import REGISTRY, train_size
from voc_controller.pipeline import initialize, write_json


def contexts(block):
    rows = [('uniform', a, r) for r in range(2) for a in ACTION_IDS]
    rows += [(kind, None, r) for r in range(2) for kind in
        ('round_robin', 'half_stop_long', 'half_short_restart', 'half_stop_verify')]
    random.Random(20261111+block).shuffle(rows); return rows


def collect(config, output):
    def preflight(cfg, spec, problems):
        require(cfg.purpose == 'development' and cfg.answer_budget == 4096 and len(problems) == 128
            and spec['repeats'] == 2 and cfg.seeds == [42], 'Changed pilot collection')
    cfg, spec, problems, backend, dst, m = initialize(config, output, 'tail_stage_training', preflight)
    reg = json.loads(REGISTRY.read_text())
    require(not backend.fixture_only and m['dataset']['sha256'] == reg['cohort_sha256']['train128.jsonl']
        and m['source_sha256'] == '6942cb5a2ed975e819e4248862a4373b5b727017eaee0f283d173a10a508dfe7', 'Wrong real training bank/solver')
    m.update(source_script_sha256=digest(__file__), source_registry_sha256=digest(REGISTRY),
        counts={'queries': 0, 'batches': 0, 'errors': 0}, started_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(dst/'manifest.json', m); items = []; n = 128; started = time.perf_counter()
    with ContinuousBackend(backend) as adapter, (dst/'resource-batches.jsonl').open('x') as fh:
        for block in range(16):
            if block*8 >= n: break
            group = problems[8*block:8*(block+1)]; block_start = time.perf_counter(); states, prefix_s = prefixes(adapter, group)
            observed = {s.id: {a: [] for a in available(s)} for s in states}
            for kind, target, repeat in contexts(block):
                require(time.time() < int(os.environ['VOC_COLLECTION_DEADLINE']), 'Protected collection deadline')
                requested = requested_actions(kind, target, repeat, block)
                acts = [a if a in available(s) else REFERENCE if REFERENCE in available(s) else 'STOP'
                    for a, s in zip(requested, states)]
                event_start = len(adapter.events); result, wall = action_results(adapter, group, states, acts, repeat)
                queries = []
                for s, wanted, a, (row, latency, plan) in zip(states, requested, acts, result):
                    queries.append({'state': s.to_dict(), 'decision': {'action_id': a, 'requested_action_id': wanted,
                        'action': SPECS[a][0], 'budget': SPECS[a][1], **plan}, 'repeat': repeat,
                        'action_record': row, 'latency_seconds': latency, 'correct': row['correct']})
                    if kind == 'uniform' and target in observed[s.id]: observed[s.id][target].append(row)
                b = {'block_index': block, 'kind': kind, 'target_action_id': target, 'repeat': repeat,
                    'queries': queries, 'action_wall_seconds': wall, 'prefix_wall_seconds': prefix_s,
                    'feature_stage': {'wall_seconds': 0., 'gpu_forward_calls': 0},
                    'engine_trace': adapter.events[event_start:], 'cost_role': 'Training-only paired labels and physical contexts.'}
                fh.write(json.dumps(b)+'\n'); fh.flush(); m['counts']['queries'] += 8; m['counts']['batches'] += 1
            for s in states:
                labels = {}
                for a, samples in observed[s.id].items():
                    require(len(samples) == 2, 'Lost uniform training rollout')
                    labels[a] = [float(np.mean([r['correct'] for r in samples])),
                        float(np.mean([r['cost']['generated_tokens'] for r in samples])/1024),
                        float(np.mean([r['cost']['input_tokens_submitted'] for r in samples])/1024)]
                items.append({'state': s.to_dict(), 'question_key': ' '.join(s.question.split()), 'observed': labels})
            write_json(dst/'new-training-items.json', items)
            if block == 0:
                lock = train_size(time.perf_counter()-block_start, int(os.environ['VOC_DEADLINE_EPOCH'])-time.time())
                write_json(dst/'TRAIN_SIZE_LOCK.json', lock); n = lock['questions']; require(n >= 64, 'No complete pilot bank fits')
            m.update(wall_s=time.perf_counter()-started, current_block=block,
                planned_training_questions=n); write_json(dst/'manifest.json', m)
            print(json.dumps({'training_block_complete': block, 'planned_questions': n, **m['counts']}), flush=True)
    require(len(items) == n and m['counts']['batches'] == n//8*20, 'Incomplete pilot training')
    m.update(status='complete', collected_question_ids=[r['state']['problem_id'] for r in items],
        new_training_questions=n, wall_s=time.perf_counter()-started, finished_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(dst/'manifest.json', m); return m


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(); p.add_argument('--config', required=True); p.add_argument('--output', required=True)
    a = p.parse_args(); collect(a.config, a.output)
