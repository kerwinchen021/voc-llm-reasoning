"""New paired outcomes with the frozen encoder, for training only."""
from datetime import datetime, timezone
import json, os, random, time
from pathlib import Path
import numpy as np
from scripts.audit_compare_study import digest, require
from scripts.advantage_design import REGISTRY, ENCODER, TRAIN_ACTIONS
from scripts.collect_joint_v2 import action_results, requested_actions
from scripts.continuous_backend import ContinuousBackend
from scripts.measure_batch_voc import prefixes, persist_features
from scripts.measure_tail_stage import exact_hidden_batch
from scripts.joint_actions_v2 import REFERENCE, SPECS, available
from scripts.semantic_features import prefix_hash
from voc_controller.pipeline import initialize, write_json


class Features:
    def __init__(self, path=ENCODER):
        from scripts.lora_value_controller import load_trained
        self.net, r = load_trained(Path(path))
        self.metadata = {k: r[k] for k in ('model_id', 'revision', 'adapter_and_head_sha256')}
    def extract(self, states, family=None):
        import torch
        torch.cuda.synchronize(); start = time.perf_counter()
        h = exact_hidden_batch(self.net, states); torch.cuda.synchronize()
        return h, dict(wall_seconds=time.perf_counter()-start, gpu_forward_calls=1, gpu_sequences=len(states),
            prefix_sha256=[prefix_hash(s) for s in states], source='One frozen prior LoRA exact-prefix batched BF16 forward; no truncation.')


def contexts(block):
    rows = [('uniform', a, r) for r in range(2) for a in TRAIN_ACTIONS]
    rows += [('half_stop_long', None, 0), ('half_short_restart', None, 0)]
    random.Random(20261112+block).shuffle(rows)
    return rows


def collection_size(block_seconds, seconds_left):
    for n in (256, 192, 128):
        if 1.15*block_seconds*n/8+9000 <= seconds_left: return n
    return 0


def collect(config, output):
    def preflight(cfg, spec, problems):
        require(cfg.purpose == 'development' and cfg.answer_budget == 4096 and len(problems) == 256
            and cfg.seeds == [42] and spec['repeats'] == 2, 'Changed new fitting protocol')
    cfg, spec, problems, backend, dst, m = initialize(config, output, 'advantage_fitting', preflight)
    reg = json.loads(REGISTRY.read_text())
    require(not backend.fixture_only and m['dataset']['sha256'] == reg['cohort_sha256']['train256.jsonl'], 'Wrong fitting bank')
    extractor = Features(); items = []; vectors = []; n = 256; start = time.perf_counter()
    m.update(source_script_sha256=digest(__file__), source_registry_sha256=digest(REGISTRY),
        frozen_encoder=extractor.metadata, counts=dict(queries=0, batches=0, errors=0),
        uniform_label_repeats=2, started_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(dst/'manifest.json', m)
    with ContinuousBackend(backend) as adapter, (dst/'resource-batches.jsonl').open('x') as fh:
        for block in range(32):
            if 8*block >= n: break
            began = time.perf_counter(); group = problems[8*block:8*(block+1)]
            states, prefix_s = prefixes(adapter, group); hidden, feature = extractor.extract(states)
            vectors.extend(hidden.copy()); persist_features(dst/'features.npy', vectors)
            observed = {s.id: {a: [] for a in TRAIN_ACTIONS if a in available(s)} for s in states}
            for kind, target, repeat in contexts(block):
                require(time.time() < int(os.environ['VOC_COLLECTION_DEADLINE']), 'Protected collection deadline')
                requested = requested_actions(kind, target, repeat, block)
                acts = [a if a in available(s) else REFERENCE if REFERENCE in available(s) else 'STOP' for a, s in zip(requested, states)]
                event_start = len(adapter.events); results, wall = action_results(adapter, group, states, acts, repeat)
                queries = []
                for s, wanted, a, (row, latency, intervention) in zip(states, requested, acts, results):
                    queries.append(dict(state=s.to_dict(), decision=dict(action_id=a, requested_action_id=wanted,
                        action=SPECS[a][0], budget=SPECS[a][1], **intervention), repeat=repeat,
                        action_record=row, latency_seconds=latency, correct=row['correct']))
                    if kind == 'uniform' and target in observed[s.id]: observed[s.id][target].append(row)
                b = dict(block_index=block, kind=kind, target_action_id=target, repeat=repeat, queries=queries,
                    action_wall_seconds=wall, prefix_wall_seconds=prefix_s, feature_stage=feature,
                    engine_trace=adapter.events[event_start:])
                fh.write(json.dumps(b)+'\n'); fh.flush(); m['counts']['queries'] += 8; m['counts']['batches'] += 1
            for s in states:
                labels = {}
                for a, samples in observed[s.id].items():
                    require(len(samples) == 2, 'Lost paired label')
                    labels[a] = [float(np.mean([r['correct'] for r in samples])),
                        float(np.mean([r['cost']['generated_tokens'] for r in samples])/1024),
                        float(np.mean([r['cost']['input_tokens_submitted'] for r in samples])/1024)]
                items.append(dict(state=s.to_dict(), question_key=' '.join(s.question.split()), observed=labels))
            write_json(dst/'new-training-items.json', items)
            if block == 0:
                elapsed = time.perf_counter()-began
                n = collection_size(elapsed, int(os.environ['VOC_DEADLINE_EPOCH'])-time.time())
                write_json(dst/'TRAIN_SIZE_LOCK.json', dict(questions=n, first_block_seconds=elapsed,
                    remaining_seconds=int(os.environ['VOC_DEADLINE_EPOCH'])-time.time(), basis='Time only; reserve9000s for fitting, timing and confirmation.'))
                require(n >= 128, 'No complete registered new fitting cohort fits')
            m.update(wall_s=time.perf_counter()-start, planned_training_questions=n, completed_blocks=block+1)
            write_json(dst/'manifest.json', m); print(json.dumps(dict(block_complete=block, questions=n, **m['counts'])), flush=True)
    require(len(items) == n and len(vectors) == n and m['counts']['batches'] == n//8*12, 'Incomplete new fitting data')
    m.update(status='complete', new_training_questions=n, collected_question_ids=[r['state']['problem_id'] for r in items],
        wall_s=time.perf_counter()-start, finished_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(dst/'manifest.json', m)
    return m


if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--config', required=True); p.add_argument('--output', required=True)
    a=p.parse_args(); collect(a.config, a.output)
