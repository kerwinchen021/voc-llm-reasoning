"""Small same-question pilot with shared batched encoder implementation."""
from __future__ import annotations
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import time
import numpy as np
from scripts.audit_compare_study import digest, require
from scripts.batch_tail_allocator import choose as tail_choose, load_models
from scripts.joint_actions_v2 import REFERENCE, SPECS, available
from scripts.joint_budgeted_v3 import choose as old_choose
from scripts.measure_lora_study import measured
from scripts.measure_batch_voc import persist_features
from scripts.continuous_backend import ContinuousBackend
from scripts.semantic_features import prefix_hash
from scripts.tail_stage_design import REGISTRY, OLD_MODEL, configurations
from voc_controller.pipeline import initialize, write_json


def exact_hidden_batch(net, states, device='cuda'):
    import torch
    tokens = [list(s.prompt+s.reasoning) for s in states]
    require(all(0 < len(row) <= 8192 for row in tokens), 'Do not truncate exact causal prefixes')
    width = max(map(len, tokens)); ids = torch.full((len(tokens), width), 151645, dtype=torch.long, device=device)
    attention = torch.zeros_like(ids)
    for i, row in enumerate(tokens): ids[i, :len(row)] = torch.tensor(row, device=device); attention[i, :len(row)] = 1
    with torch.inference_mode():
        h = net.base(input_ids=ids, attention_mask=attention, use_cache=False).last_hidden_state
        vectors = h[torch.arange(len(states), device=device), attention.sum(1)-1].float().cpu().numpy().copy()
    require(vectors.shape == (len(states), 1024) and np.isfinite(vectors).all(), 'Invalid learned features')
    return vectors


class Features:
    def __init__(self, new_model):
        from scripts.lora_value_controller import load_trained
        self.networks = {}; self.metadata = {}
        for kind, folder in (('lora_old', OLD_MODEL), ('tail', new_model)):
            net, record = load_trained(folder); self.networks[kind] = net
            self.metadata[kind] = {k: record[k] for k in ('model_id', 'revision', 'adapter_and_head_sha256')}
    def extract(self, states, kind):
        import torch
        torch.cuda.synchronize(); start = time.perf_counter()
        vectors = exact_hidden_batch(self.networks[kind], states)
        torch.cuda.synchronize()
        return vectors, {'wall_seconds': time.perf_counter()-start, 'gpu_forward_calls': 1,
            'gpu_sequences': len(states), 'prefix_sha256': [prefix_hash(s) for s in states],
            'source': 'One exact-prefix BF16 learned encoder batch for both old/new policies; no truncation/cache.'}


def select(cell, states, features, models, prefix_s, feature_s):
    family = cell['family']; values = resource = meta = None
    if family == 'fixed':
        if 'action_id' in cell:
            aa = [cell['action_id'] if cell['action_id'] in available(s) else REFERENCE
                if REFERENCE in available(s) else 'STOP' for s in states]
            budgets = [SPECS[a][1] for a in aa]
        else:
            budgets = [cell['budget'] if s.finish_reason == 'length' else 0 for s in states]
            aa = ['CONTINUE'+str(b) if b else 'STOP' for b in budgets]
    elif family == 'lora_old':
        aa, values, resource, meta = old_choose(models['old'], states, features, mode='budgeted',
            prefix_seconds=prefix_s, feature_seconds=feature_s)
        budgets = [SPECS[a][1] for a in aa]
    else:
        aa, values, resource, meta = tail_choose(models['new'], models['cost'], states, features,
            quality_risk=cell['quality_risk'], cost_ratio=cell['cost_ratio'], latency_ratio=cell['latency_ratio'],
            prefix_seconds=prefix_s, feature_seconds=feature_s)
        # Audit deterministic decisions separately from the real timing ledger.
        meta.pop('planning_wall_seconds')
        budgets = [SPECS[a][1] for a in aa]
    return aa, budgets, values, resource, meta


def evaluate(config, output, model, blocks=4, role='smoke'):
    require(blocks in (1, 4), 'Only training-free timing8 or full smoke32 is allowed')
    reg = json.loads(REGISTRY.read_text())
    cfg, spec, problems, backend, dst, m = initialize(config, output, 'tail_stage_smoke', None)
    require(role in ('timing', 'smoke') and (role != 'timing' or blocks == 1), 'Invalid measurement role')
    bank = 'timing8.jsonl' if role == 'timing' else 'smoke32.jsonl'
    require(not backend.fixture_only and m['dataset']['sha256'] == reg['cohort_sha256'][bank]
        and m['source_sha256'] == '6942cb5a2ed975e819e4248862a4373b5b727017eaee0f283d173a10a508dfe7', 'Wrong real measurement bank/solver')
    problems = problems[:8*blocks]
    new, cost = load_models(Path(model)/'controller.json', Path(model)/'resource-model.json')
    old = json.loads((OLD_MODEL/'controller.json').read_text()); old['gpu_usd_per_hour'] = new['gpu_usd_per_hour']
    if role == 'smoke':
        require(not {' '.join(p.question.split()) for p in problems}&set(new['training_questions']), 'Train/smoke overlap')
    models = {'new': new, 'old': old, 'cost': cost}; extractor = Features(Path(model)); cells = configurations()
    rng = random.Random(42); rng.shuffle(cells); handles = {}; arrays = {}
    for cell in cells:
        folder = dst/cell['name']; folder.mkdir(); handles[cell['name']] = {n: (folder/(n+'.jsonl')).open('x') for n in ('states', 'batches')}; arrays[cell['name']] = []
    m.update(configurations=sorted(cells, key=lambda c: c['configuration_id']),
        pilot_only=True, blocks=blocks, role=role, evaluated_question_ids=[p.id for p in problems],
        source_script_sha256=digest(__file__), model_sha256={
            'new': digest(Path(model)/'controller.json'), 'cost': digest(Path(model)/'resource-model.json'),
            'old': digest(OLD_MODEL/'controller.json')}, feature_models=extractor.metadata,
        source_registry_sha256=digest(REGISTRY), feature_extraction_shared_across_methods=True,
        old_policy_gpu_rate_repriced_only=new['gpu_usd_per_hour'],
        started_at_utc=datetime.now(timezone.utc).isoformat(), counts={'queries': 0, 'batches': 0, 'errors': 0})
    write_json(dst/'manifest.json', m); started = time.perf_counter()
    try:
        with ContinuousBackend(backend) as adapter:
            for block in range(blocks):
                rotation = 7*block % len(cells)
                for cell in cells[rotation:]+cells[:rotation]:
                    name = cell['name']; out = handles[name]
                    def save_choice(row): out['states'].write(json.dumps(row)+'\n'); out['states'].flush()
                    def save_features(v):
                        first = len(arrays[name]); arrays[name].extend(v.copy()); persist_features(dst/name/'features.npy', arrays[name])
                        return list(range(first, first+len(v)))
                    b = measured(adapter, problems[8*block:8*(block+1)], cell, models, extractor,
                        f'block{block}:{name}:0', save_choice, save_features, select_policy=select)
                    b['block_index'] = block; out['batches'].write(json.dumps(b)+'\n'); out['batches'].flush()
                    m['counts']['queries'] += 8; m['counts']['batches'] += 1
                    m.update(wall_s=time.perf_counter()-started); write_json(dst/'manifest.json', m)
                    print(json.dumps({'smoke_configuration_complete': name, 'block': block, **m['counts']}), flush=True)
        m['status'] = 'complete'
    finally:
        for out in handles.values():
            for file in out.values(): file.close()
        m.update(wall_s=time.perf_counter()-started, finished_at_utc=datetime.now(timezone.utc).isoformat()); write_json(dst/'manifest.json', m)
    return m


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    for name in ('config', 'output', 'model'): p.add_argument('--'+name, required=True)
    p.add_argument('--blocks', type=int, default=4); p.add_argument('--role', default='smoke'); a = p.parse_args()
    evaluate(a.config, a.output, a.model, a.blocks, a.role)
