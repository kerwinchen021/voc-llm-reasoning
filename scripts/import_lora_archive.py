"""Preserve LoRA model/decisions before opening any fresh confirmation outcomes."""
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
    p = PurePosixPath(name); require(p.parts and not p.is_absolute() and '..' not in p.parts, 'Unsafe archive member')
    require(stage in ('training', 'choices', 'full'), 'Unknown stage')
    if stage == 'full': return True
    if p.parts[0] == 'model': return True
    if stage == 'training': return name in ('MODEL_FREEZE.json', 'hardware.json', 'study-plan.json')
    if p.parts[0] == 'test':
        return name == 'test/manifest.json' or (len(p.parts) == 3 and p.name in ('states.jsonl', 'features.npy'))
    if p.parts[0] == 'timing8': return True
    return len(p.parts) == 1 and (p.suffix == '.json' or p.name in ('exit_code.txt', 'finished_at.txt'))


def seal_paths(destination):
    root = Path(destination)/'run'
    return [root/n for n in ('MODEL_FREEZE.json', 'TEST_SIZE_LOCK.json', 'completed.json', 'test/manifest.json')] + sorted(
        [p for p in (root/'model').rglob('*') if p.is_file()] +
        [*root.glob('test/*/states.jsonl'), *root.glob('test/*/features.npy')])


def import_archive(archive, destination, source_commit, stage, choice_commit=None):
    archive, destination = Path(archive), Path(destination)
    if stage == 'full':
        require(choice_commit, 'Fresh outcomes need a pushed causal-choice/model seal')
        branch = subprocess.check_output(['git', 'ls-remote', 'origin', 'refs/heads/panfeng-jiang'], text=True).split()[0]
        subprocess.check_call(['git', 'merge-base', '--is-ancestor', choice_commit, branch])
        require_committed_files(seal_paths(destination), choice_commit)
    files = {}; prefix = PurePosixPath('outputs/lora-voc-study')
    with tarfile.open(archive) as incoming:
        seen = set()
        for member in incoming.getmembers():
            path = PurePosixPath(member.name)
            require(not path.is_absolute() and '..' not in path.parts, 'Unsafe archive path')
            if member.isdir(): continue
            require(member.isfile() and path.is_relative_to(prefix), 'Unexpected member type or root')
            relative = path.relative_to(prefix).as_posix(); require(relative not in seen, 'Duplicate archive member'); seen.add(relative)
            if not accepted(relative, stage): continue
            content = incoming.extractfile(member).read(); immutable_write(destination/'run'/relative, content)
            files[relative] = hashlib.sha256(content).hexdigest()
    require('model/controller.json' in files and 'model/adapter_and_head.safetensors' in files and 'MODEL_FREEZE.json' in files,
            'Missing frozen model or trained adapter')
    if stage != 'training': require('test/manifest.json' in files and any(n.startswith('test/') and n.endswith('/states.jsonl') for n in files), 'Missing causal choices')
    sources = ('measure_lora_study.py', 'run_lora_study.py', 'lora_study_design.py', 'lora_features.py',
        'lora_value_controller.py', 'lora_value_math.py', 'train_lora_action_values.py', 'joint_budgeted_v3.py',
        'joint_confidence_value_v3.py', 'joint_actions_v2.py', 'joint_value_v2.py', 'collect_joint_v2.py',
        'continuous_backend.py', 'semantic_features.py')
    for name in sources:
        immutable_write(destination/'executed_source'/name, subprocess.check_output(['git', 'show', source_commit+':scripts/'+name]))
    immutable_write(destination/'EXECUTED_SOURCE_COMMIT', (source_commit+'\n').encode())
    proof = {'stage': stage, 'source_commit': source_commit, 'archive_sha256': digest(archive), 'imported_raw_sha256': files,
        'heldout_outcomes_opened_by_importer': stage == 'full', 'choice_seal_commit': choice_commit,
        'raw_files_rewritten': False, 'source_sha256': digest(__file__)}
    immutable_write(destination/('IMPORT_'+stage.upper()+'.json'), (json.dumps(proof, indent=2)+'\n').encode())
    return proof


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'destination', 'source-commit'): parser.add_argument('--'+name, required=True)
    parser.add_argument('--stage', required=True, choices=('training', 'choices', 'full')); parser.add_argument('--choice-commit')
    a = parser.parse_args(); r = import_archive(a.archive, a.destination, a.source_commit, a.stage, a.choice_commit)
    print(json.dumps({'files': len(r['imported_raw_sha256']), 'outcomes_opened': r['heldout_outcomes_opened_by_importer']}))
