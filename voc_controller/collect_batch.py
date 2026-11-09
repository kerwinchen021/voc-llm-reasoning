"""Collect same-prefix labels concurrently; never use batch timings as solo latency."""
from concurrent.futures import ThreadPoolExecutor
import json
import time

from voc_baseline.data import partition_for
from voc_baseline.inference import derived_seed
from .actions import execute
from .batching import BatchingBackend
from .pipeline import grade, initialize, write_json
from .state import checkpoint, features


def collect_batched(config_path, output):
    def check(config, spec, problems):
        if config.backend != 'vllm' or len(spec['checkpoints']) != 1 or len(spec['remaining_budgets']) != 1 or len(config.seeds) != 1:
            raise ValueError('Batched training needs vLLM, one checkpoint/budget and one prefix seed')
    config, spec, problems, backend, destination, manifest = initialize(config_path, output, 'collect', preflight=check)
    counts = {'states': 0, 'rollouts': 0, 'checkpoint_errors': 0, 'rollout_errors': 0}
    manifest['timing_scope'] = 'Training batch-context elapsed only; not single-policy deployment latency. Evaluation is single-request.'
    started = time.perf_counter()
    from .state import eligible
    try:
        with (destination/'states.jsonl').open('x') as states, (destination/'rollouts.jsonl').open('x') as rows, \
             (destination/'errors.jsonl').open('x') as errors, BatchingBackend(backend) as batching, \
             ThreadPoolExecutor(max_workers=16) as pool:
            for problem in problems:
                try:
                    state = checkpoint(backend, problem, spec['checkpoints'][0], spec['remaining_tokens'], config.seeds[0])
                except Exception as error:
                    errors.write(json.dumps({'problem_id': problem.id, 'error': str(error)})+'\n'); errors.flush()
                    counts['checkpoint_errors'] += 1
                    continue
                allowed = eligible(state, spec['step_tokens'], config.answer_budget, spec['actions'])
                states.write(json.dumps({'state_id': state.id, 'state': state.to_dict(), 'features': features(state),
                                         'partition': partition_for(problem.question), 'eligible': allowed,
                                         'fixture_only': False})+'\n'); states.flush()
                counts['states'] += 1
                tasks = []
                def run(action, repeat, seed):
                    row = grade(execute(batching, state, action, spec['step_tokens'], config.answer_budget, seed, spec['actions']), problem)
                    row.update(repeat=repeat, fixture_only=False, timing_scope='training_batch_context')
                    return row
                for repeat in range(spec['repeats']):
                    seed = derived_seed(state.prefix_seed, state.id, f'rollout:{repeat}')
                    for action in allowed:
                        tasks.append(pool.submit(run, action, repeat, seed))
                # Persist in predeclared action/repeat order, never completion order.
                for task in tasks:
                    row = task.result()
                    rows.write(json.dumps(row)+'\n'); rows.flush()
                    counts['rollouts'] += 1
                    counts['rollout_errors'] += row['status'] in ('runtime_error', 'grading_error', 'unresolved_gold')
                manifest.update(counts=dict(counts), collection_wall_s=time.perf_counter()-started,
                                batch_sizes=list(batching.batch_sizes))
                write_json(destination/'manifest.json', manifest)
                print(f"batch_training_done={problem.id} states={counts['states']} rollouts={counts['rollouts']}", flush=True)
        manifest['status'] = 'complete' if not counts['checkpoint_errors'] and not counts['rollout_errors'] else 'complete_with_errors'
    except BaseException:
        manifest['status'] = 'interrupted_or_rejected'
        raise
    finally:
        manifest.update(counts=dict(counts), collection_wall_s=time.perf_counter()-started)
        write_json(destination/'manifest.json', manifest)
    return manifest
