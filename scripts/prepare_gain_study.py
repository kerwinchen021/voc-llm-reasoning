"""Freeze new train/calibration and test membership before generating outcomes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random

from voc_baseline.data import partition_for

REVISION = '740312add88f781978c0658806c59bc2815b9866'


def prepare(train_rows, test_rows, forbidden, seed=20261109, train_count=35, calibration_count=15, test_count=50):
    seen = {' '.join(q.split()) for q in forbidden}
    groups = {'train': [], 'validation': []}
    indices = list(range(len(train_rows)))
    random.Random(seed).shuffle(indices)
    for index in indices:
        row = train_rows[index]
        key = ' '.join(row['question'].split())
        if key in seen:
            continue
        seen.add(key)
        groups[partition_for(row['question'])].append((index, row))
    selected = groups['train'][:train_count]+groups['validation'][:calibration_count]
    if len(selected) != train_count+calibration_count:
        raise ValueError('Insufficient fresh training/calibration questions')
    random.Random(seed+1).shuffle(selected)
    training = [{'id': f'gsm8k:train:{index}', 'question': row['question'],
                 'answer': row['answer'].rsplit('####', 1)[1].strip(), 'grader': 'numeric_v2'}
                for index, row in selected]
    forbidden_test = {' '.join(q.split()) for q in forbidden} | {' '.join(r['question'].split()) for r in training}
    test_indices = list(range(len(test_rows)))
    random.Random(seed+2).shuffle(test_indices)
    testing = []
    for index in test_indices:
        row = test_rows[index]
        key = ' '.join(row['question'].split())
        if key in forbidden_test:
            continue
        forbidden_test.add(key)
        testing.append({'id': f'gsm8k:test:{index}', 'question': row['question'],
                        'answer': row['answer'].rsplit('####', 1)[1].strip(), 'grader': 'numeric_v2'})
        if len(testing) == test_count:
            break
    if len(testing) != test_count:
        raise ValueError('Insufficient fresh test questions')
    return training, testing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-parquet', required=True)
    parser.add_argument('--test-parquet', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--fit-count', type=int, default=35)
    parser.add_argument('--calibration-count', type=int, default=15)
    parser.add_argument('--test-count', type=int, default=50)
    args = parser.parse_args()
    import pyarrow.parquet as pq
    forbidden = []
    inputs = ['artifacts/repeat4-investment-20261109/collection/states.jsonl',
              'artifacts/compare30-20261109/raw/states.jsonl']
    for name in inputs:
        forbidden.extend(json.loads(line)['state']['question'] for line in Path(name).read_text().splitlines())
    training, testing = prepare(pq.read_table(args.train_parquet).to_pylist(),
                                pq.read_table(args.test_parquet).to_pylist(), forbidden,
                                train_count=args.fit_count, calibration_count=args.calibration_count,
                                test_count=args.test_count)
    destination = Path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    for name, rows in [(f'train{len(training)}.jsonl', training), (f'test{len(testing)}.jsonl', testing)]:
        path = destination/name
        if path.exists():
            raise ValueError('Refuse to overwrite frozen cohorts')
        path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    report = {'dataset': 'openai/gsm8k', 'revision': REVISION, 'selection_seed': 20261109,
              'new_training_questions': len(training),
              'fit_calibration_counts': {p: sum(partition_for(r['question']) == p for r in training)
                                         for p in ('train', 'validation')},
              'fresh_test_questions': len(testing), 'excluded_previously_seen_questions': len(forbidden),
              'graders': ['numeric_v2'],
              'training_ids': [r['id'] for r in training], 'test_ids': [r['id'] for r in testing],
              'cohort_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in destination.glob('*.jsonl')},
              'source_parquet_sha256': {key: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                                        for key, path in [('train', args.train_parquet), ('test', args.test_parquet)]}}
    (destination/'manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: report[k] for k in ('new_training_questions', 'fit_calibration_counts', 'fresh_test_questions')}, indent=2))


if __name__ == '__main__':
    main()
