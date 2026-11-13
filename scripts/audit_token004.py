"""Verify the delivered Git tree, replay each sealed choice, and regrade official answers."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path, PurePosixPath
import random
import shutil
import tarfile

import numpy as np

from scripts.audit_batch_study import trace_check
from scripts.audit_budget_trial import CORE_SHA
from scripts.audit_compare_study import digest, require
from scripts.audit_dense_stop import official
from scripts.audit_gain_study import check_grades, max_numeric_difference
from scripts.audit_joint_v2 import ledger
from scripts.measure_token004 import load_models, resource_scales, select
from scripts.run_token004_cloud import PRIVATE, source_paths
from scripts.semantic_features import MODEL, REVISION, prefix_hash
from scripts.token004_design import CALIBRATION_NAMES, COHORT, NEW_PRIMARY, ORIGINAL, REFERENCE, STUDY, cells, gate, summarize
from scripts.verify_study_source import verify
from voc_controller.pipeline import read_jsonl, write_json
from voc_controller.state import State


def read(path):
    return json.loads(path.read_text())


def unpack(archive, directory):
    """Extract only regular, relative result files below the known guest directory."""
    prefix = PurePosixPath('outputs/token004-study')
    with tarfile.open(archive, 'r:gz') as bundle:
        seen = set()
        for member in bundle:
            path = PurePosixPath(member.name)
            require(path.is_relative_to(prefix) and '..' not in path.parts and path not in seen,
                    'Unexpected or duplicate result archive path')
            seen.add(path)
            target = directory / path.relative_to(prefix)
            if member.isdir():
                target.mkdir(exist_ok=True, parents=True)
            else:
                require(member.isfile(), 'Invalid result archive member')
                target.parent.mkdir(exist_ok=True, parents=True)
                with target.open('wb') as stream:
                    shutil.copyfileobj(bundle.extractfile(member), stream)


def audit_phase(raw, phase, models, gold, source, calibration):
    folder = raw / phase
    manifest = read(folder/'manifest.json')
    seed = 1337 if phase == 'repeat128' else 42
    registered = read(COHORT/'manifest.json')
    ids = [r['id'] for r in read_jsonl(COHORT/(phase+'.jsonl'))]
    if phase in ('cal64', 'dev64'):
        random.Random(42).shuffle(ids)
    names = CALIBRATION_NAMES if phase == 'cal64' else ((REFERENCE, ORIGINAL, NEW_PRIMARY) if phase == 'repeat128' else None)
    grid = [c for c in cells() if names is None or c['name'] in names]
    random.Random(42).shuffle(grid)
    n = len(ids)
    require(manifest['status']=='complete' and manifest['phase']==phase and manifest['seed']==seed
            and manifest['calibration']==calibration and manifest['configurations']==grid
            and manifest['complete_batches']==manifest['expected_batches']==n//8*len(grid), 'Incomplete phase')
    require(manifest['dataset']['ids']==ids and len(set(ids))==n and manifest['graders']==['numeric_v2']
            and manifest['dataset']['sha256']==registered['cohort_sha256'][phase+'.jsonl']
            and manifest['tail_model_sha256']==registered['tail_model_sha256']==digest(STUDY/'tail-model.json'),
            'Question, grade or model seal mismatch')
    runtime = manifest['model']
    require(manifest['git_commit']==source and manifest['source_sha256']==CORE_SHA and not manifest['fixture_only']
            and runtime['model_id']==MODEL and runtime['resolved_revision']==REVISION and runtime['backend']=='vllm'
            and runtime['device']=='cuda' and runtime['dtype']=='float16' and not runtime['prefix_caching']
            and manifest['run_config']['answer_budget']==4096 and manifest['run_config']['seeds']==[seed],
            'Changed solver or deployment source')
    summaries, pairs, starts = [], {}, []
    delay = difference = 0.
    total = 0
    for cell in grid:
        name = cell['name']
        records = read_jsonl(folder/name/'batches.jsonl')
        choices = read_jsonl(folder/name/'states.jsonl')
        uses = cell['family'] != 'fixed'
        features = np.load(folder/name/'features.npy', allow_pickle=False) if uses else None
        mapping = {(r['batch_id'],r['state_id']):r for r in choices}
        require(len(records)==n//8 and len(mapping)==len(choices)==n, 'Missing decisions')
        if uses:
            require(features.shape==(n,1024) and features.dtype==np.float32 and np.isfinite(features).all(), 'Invalid encoder vectors')
        seen, compact = [], {}
        for i, batch in enumerate(records):
            bid = f'{phase}:{i}:{name}'
            queries = batch['queries']
            states = [State.from_dict(q['state']) for q in queries]
            require(batch['batch_id']==bid and batch['block_index']==i and batch['seed']==seed
                    and batch['status']=='complete' and batch['actual_batch_size']==batch['requested_batch_size']==8
                    and batch['configuration']==cell and batch['configuration_id']==cell['configuration_id']
                    and batch['gpu_count']==1 and not batch['fixture_only'] and batch['offline_grading_excluded']
                    and batch['checkpoint_barrier_shared_with_baselines']
                    and [s.problem_id for s in states]==ids[8*i:8*i+8], 'Changed serving batch')
            hidden, requests = [], []
            for state, q in zip(states, queries):
                choice = mapping.pop((bid,state.id))
                require(choice['state']==q['state'] and choice['decision']==q['decision']
                        and choice['configuration_id']==cell['configuration_id'] and not choice['fixture_only'], 'Unsealed choice')
                requests.extend(ledger(q,run_seed=seed))
                compact[state.problem_id] = (prefix_hash(state),q['correct'])
                if uses:
                    index = q['decision']['feature_index']
                    require(type(index) is int and 0<=index<n, 'Invalid feature index')
                    vector = features[index]
                    require(hashlib.sha256(vector.tobytes()).hexdigest()==q['decision']['feature_vector_sha256'], 'Changed feature vector')
                    hidden.append(vector)
                    seen.append(index)
            stage = batch['feature_stage']
            if uses:
                require(stage['gpu_forward_calls']==1 and stage['prefix_sha256']==[prefix_hash(s) for s in states], 'Changed encoder input')
            else:
                require(stage['gpu_forward_calls']==stage['wall_seconds']==0, 'Fixed policy encoder work')
            actions, budgets, values, resources, flags = select(cell,states,np.array(hidden) if uses else np.zeros((8,1024)),
                                                               models,batch['prefix_stage_wall_seconds'],stage['wall_seconds'])
            require(actions==[q['decision']['action_id'] for q in queries] and budgets==[q['decision']['budget'] for q in queries],
                    'Policy replay chose different actions')
            for q in queries:
                d = q['decision']
                difference = max(difference,max_numeric_difference(resources,d['predicted_resources']),max_numeric_difference(flags,d['joint_metadata']))
            if uses:
                difference = max(difference,max_numeric_difference(values,[q['decision']['predictions'] for q in queries]))
            start = datetime.fromisoformat(batch['admitted_at_utc'])
            elapsed = (datetime.fromisoformat(batch['completed_at_utc'])-start).total_seconds()
            latencies = [q['latency_seconds'] for q in queries]
            require(abs(elapsed-batch['wall_seconds'])<.1 and max(latencies)<=batch['wall_seconds']+1e-6
                    and min(latencies)+1e-6>=batch['prefix_stage_wall_seconds']+stage['wall_seconds']+batch['controller_stage_wall_seconds'],
                    'Shared clocks excluded or inconsistent')
            starts.append((start,bid))
            delay = max(delay,trace_check(batch,requests))
            total += check_grades(queries,[q['action_record'] for q in queries],gold,'numeric_v2')
        require(not mapping and (not uses or sorted(seen)==list(range(n))), 'Unmatched sealed records')
        summaries.append(summarize(name,records))
        pairs[name] = compact
    expected = []
    for i in range(n//8):
        k = i%len(grid)
        expected.extend(f"{phase}:{i}:{c['name']}" for c in grid[k:]+grid[:k])
    require([bid for _,bid in sorted(starts)]==expected and difference<1e-6, 'Order or numerical replay mismatch')
    ref = pairs[REFERENCE]
    paired = {k:dict(same_checkpoint=sum(p[0]==ref[q][0] for q,p in rows.items()),
                     wins=sum(p[1] and not ref[q][1] for q,p in rows.items()),
                     losses=sum(not p[1] and ref[q][1] for q,p in rows.items())) for k,rows in pairs.items()}
    return summaries,dict(questions=n,configurations=len(grid),physical_batches=len(starts),regraded_requests=total,
                          seed=seed,paired_vs_fixed384=paired,maximum_prediction_delta=difference,
                          maximum_trace_delay_s=delay,grades_and_token_ledgers_verified=True)


def import_run(stage, reader_python, reader_path):
    private, public = PRIVATE/stage, STUDY/stage
    public.mkdir(exist_ok=True)
    allocation = read(STUDY/(stage+'-allocation.json'))
    require(allocation['status']=='stopped' and allocation['archive_verified'] and allocation['within_cap'], 'Unclosed allocation')
    source = read(private/'source.json')
    require(source['archive_sha256']==allocation['bundle_sha256']==digest(private/'source.tar.gz')
            and allocation['source_commit']==source['source_commit'] and digest(private/'results.tar.gz')==allocation['archive_sha256'],
            'Archive integrity failed')
    shutil.copyfile(private/'source.json',public/'SOURCE_BUNDLE.json')
    (public/'EXECUTED_SOURCE_COMMIT').write_text(source['source_commit']+'\n')
    provenance = verify(public)
    inputs = source['file_sha256']
    for name in source_paths(stage):
        p = Path(name)
        if p.is_file():
            require(inputs.get(name)==digest(p), 'Frozen local input differs from delivered input: '+name)
    required_banks = ('cal64','dev64') if stage=='development' else ('test512','repeat128')
    bank_files = {f for f in inputs if f.startswith(COHORT.as_posix()+'/') and f.endswith('.jsonl')}
    require(bank_files=={str(COHORT/(phase+'.jsonl')) for phase in required_banks}, 'Unexpected or missing delivered question bank')
    provenance['delivered_question_banks'] = list(required_banks)
    raw = private/'raw'
    unpack(private/'results.tar.gz',raw)
    require((raw/'exit_code.txt').read_text().strip()=='0' and 'NVIDIA L4' in (raw/'hardware.csv').read_text(), 'Incomplete real-L4 run')
    split = 'train' if stage=='development' else 'test'
    pinned = read(Path('examples/cohorts/frozen-dense-confirm-20261113/manifest.json'))['dataset_sha256'][split]
    require(digest(f'outputs/pinned-gsm8k/{split}.parquet')==pinned, 'Official gold changed')
    gold = official(reader_python,reader_path,splits=(split,))
    report = dict(source=provenance,archive_sha256=allocation['archive_sha256'],hardware=(raw/'hardware.csv').read_text().strip(),
                  official_gsm8k_split=split,official_gsm8k_parquet_sha256=pinned,phases={})
    calibration = read(raw/'calibration.json') if stage=='development' else read(STUDY/'calibration.json')
    for phase in (('cal64','dev64') if stage=='development' else ('test512','repeat128')):
        scales = None if phase=='cal64' else calibration
        rows, checks = audit_phase(raw,phase,load_models(scales),gold,source['source_commit'],scales)
        report['phases'][phase] = checks
        if phase=='cal64':
            require(max_numeric_difference(resource_scales(raw/phase),calibration)<1e-10, 'Calibration does not reproduce')
        else:
            require(max_numeric_difference(rows,read(raw/(phase+'-summary.json')))<1e-9, 'GPU summary differs')
        if phase=='dev64':
            require(max_numeric_difference(gate(rows),read(raw/'GATE.json'))<1e-9, 'Developer gate differs')
    if stage=='development':
        for file in ('GATE.json','calibration.json'):
            shutil.copyfile(raw/file, STUDY/file)
    shutil.copyfile(private/'results.tar.gz',public/'results.tar.gz')
    report['status']='passed'
    write_json(public/'AUDIT.json',report)
    return report


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage',choices=['development','confirmation'])
    p.add_argument('--reader-python')
    p.add_argument('--reader-path')
    a = p.parse_args()
    print(json.dumps(import_run(a.stage,a.reader_python,a.reader_path)['phases'],indent=2))
