"""Import the six-action joint study without reading held-out outcomes before its Git seal.

Training and train-bank timing are development data. Test batches stay opaque
until every causal choice, model and feature file has been committed and pushed.
Existing raw bytes are checked, never replaced.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile

from scripts.audit_budget_trial import require_committed_files
from scripts.audit_compare_study import digest, require
from scripts.import_budget_archive import immutable_write


def accepted(name, stage):
    path = PurePosixPath(name)
    require(not path.is_absolute() and '..' not in path.parts and path.parts, 'Unsafe member')
    if stage == 'full':
        return True
    if path.parts[0] == 'test':
        return stage == 'choices' and (name == 'test/manifest.json' or
            (len(path.parts) == 3 and path.name in ('states.jsonl', 'features.npy')))
    if path.parts[0] in ('training', 'model', 'timing8', 'smoke'):
        return True
    return len(path.parts) == 1 and (path.suffix == '.json' or
                                    path.name in ('exit_code.txt', 'finished_at.txt'))


def seal_paths(destination):
    root = Path(destination) / 'run'
    return [root / n for n in ('MODEL_FREEZE.json', 'TEST_SIZE_LOCK.json', 'completed.json',
        'model/controller.json', 'model/TRAINING_REPORT.json', 'test/manifest.json')] + sorted(
        [*root.glob('test/*/states.jsonl'), *root.glob('test/*/features.npy')]) + (
        [root/'FROZEN_RESUME.json'] if (root/'FROZEN_RESUME.json').exists() else [])


def import_archive(archive, destination, source_commit, stage, choice_commit=None):
    archive, destination = Path(archive), Path(destination)
    require(stage in ('training', 'choices', 'full'), 'Invalid stage')
    if stage == 'full':
        require(choice_commit, 'Full import needs a pushed pre-outcome Git seal')
        branch = subprocess.check_output(['git', 'ls-remote', 'origin', 'refs/heads/panfeng-jiang'], text=True).split()[0]
        subprocess.check_call(['git', 'merge-base', '--is-ancestor', choice_commit, branch])
        require_committed_files(seal_paths(destination), choice_commit)
    files = {}
    prefix = PurePosixPath('outputs/joint-voc-v2')
    with tarfile.open(archive) as incoming:
        seen = set()
        for member in incoming.getmembers():
            path = PurePosixPath(member.name)
            require(not path.is_absolute() and '..' not in path.parts, 'Unsafe archive path')
            if member.isdir():
                continue
            require(member.isfile() and path.is_relative_to(prefix), 'Unexpected member type/location')
            relative = path.relative_to(prefix).as_posix()
            require(relative not in seen, 'Duplicate member'); seen.add(relative)
            if not accepted(relative, stage):
                continue
            content = incoming.extractfile(member).read()
            immutable_write(destination / 'run' / relative, content)
            files[relative] = hashlib.sha256(content).hexdigest()
    require('model/controller.json' in files and 'MODEL_FREEZE.json' in files, 'Missing frozen training')
    if stage in ('choices', 'full'):
        require('test/manifest.json' in files and any(n.startswith('test/') and n.endswith('/states.jsonl') for n in files),
                'No held-out causal choices')
    for name in ('measure_joint_actions_v2.py','joint_actions_v2.py','joint_value_v2.py','train_joint_actions_v2.py','collect_joint_v2.py','run_joint_v2.py','continuous_backend.py','semantic_features.py','batch_value.py'):
        payload = subprocess.check_output(['git', 'show', source_commit + ':scripts/' + name])
        immutable_write(destination / 'executed_source' / name, payload)
    immutable_write(destination / 'EXECUTED_SOURCE_COMMIT', (source_commit + '\n').encode())
    report = {'stage': stage, 'source_commit': source_commit, 'archive_sha256': digest(archive),
        'imported_raw_sha256': files, 'heldout_outcomes_opened_by_importer': stage == 'full',
        'choice_seal_commit': choice_commit, 'raw_files_rewritten': False, 'source_sha256': digest(__file__)}
    immutable_write(destination / ('IMPORT_' + stage.upper() + '.json'), (json.dumps(report, indent=2) + '\n').encode())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'destination', 'source-commit'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--stage', choices=('training', 'choices', 'full'), required=True)
    parser.add_argument('--choice-commit')
    args = parser.parse_args()
    report = import_archive(args.archive, args.destination, args.source_commit, args.stage, args.choice_commit)
    print(json.dumps({'stage': report['stage'], 'files': len(report['imported_raw_sha256']),
                      'outcomes_opened': report['heldout_outcomes_opened_by_importer']}))


if __name__ == '__main__':
    main()
