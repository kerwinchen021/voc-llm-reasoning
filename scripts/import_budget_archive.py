"""Import immutable trial files in stages without opening held-out outcomes early.

training: training labels, frozen models and plans only.
choices: also evaluation states and manifest; never evaluation rollouts.
full: all run files after the pre-unblinding seal has been pushed.
Each stage checks existing bytes rather than silently overwriting them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path,PurePosixPath
import subprocess
import tarfile

from scripts.audit_compare_study import digest,require


def accepted(name,stage):
    path=PurePosixPath(name)
    require(not path.is_absolute() and '..' not in path.parts,'Unsafe archive path')
    if stage=='full':return True
    if path.parts[0]=='secondary-full-budget':
        return stage=='choices' and name in ('secondary-full-budget/choices.jsonl','secondary-full-budget/manifest.json')
    if path.parts[0]=='evaluation':return stage=='choices' and name in ('evaluation/states.jsonl','evaluation/manifest.json','evaluation/errors.jsonl')
    if path.parts[0] in ('training20','training100'):return path.name in ('manifest.json','states.jsonl','rollouts.jsonl','errors.jsonl')
    return name in ('controller.json','budget-blind.json','controller-selection.json','budget-blind-selection.json',
        'controller-registry.json','frozen-evaluation-plan.json','test-config.json','test-data.json','test-data.jsonl',
        'completed.json','budget_guard.json','pilot_runtime_reference.json','supplement-parent-plan.json','RECOVERY.json',
        'current_phase.json') or name.endswith('-phase.json')


def immutable_write(path,content):
    if path.exists():require(path.read_bytes()==content,f'Existing frozen bytes differ: {path}')
    else:path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(content)


def import_archive(archive,destination,run_prefix,source_commit,stage):
    archive=Path(archive);destination=Path(destination);prefix=PurePosixPath(run_prefix)
    require(stage in ('training','choices','full') and not prefix.is_absolute() and '..' not in prefix.parts,'Invalid import stage/prefix')
    files={}
    with tarfile.open(archive) as incoming:
        members=incoming.getmembers();seen=set()
        for member in members:
            path=PurePosixPath(member.name)
            require(not path.is_absolute() and '..' not in path.parts,'Unsafe archive member')
            if member.isdir():continue
            require(member.isfile(),'Only regular archived files allowed')
            require(path.is_relative_to(prefix),'File outside expected run')
            relative=path.relative_to(prefix).as_posix()
            require(relative not in seen,'Duplicate archive member');seen.add(relative)
            if not accepted(relative,stage):continue
            content=incoming.extractfile(member).read()
            immutable_write(destination/'run'/relative,content)
            files[relative]=hashlib.sha256(content).hexdigest()
    require('controller.json' in files and 'frozen-evaluation-plan.json' in files,'Missing frozen model or plan')
    if stage in ('choices','full'):require('evaluation/states.jsonl' in files,'Missing saved test choices')
    if stage=='full':require('evaluation/rollouts.jsonl' in files,'Missing actual held-out rollouts')
    for original,snapshot in [('scripts/budget_gain.py','training_source.py'),('scripts/budget_trial.py','trial_source.py')]:
        content=subprocess.check_output(['git','show',f'{source_commit}:{original}'])
        immutable_write(destination/snapshot,content)
    immutable_write(destination/'EXECUTED_SOURCE_COMMIT',(source_commit+'\n').encode())
    seal={'stage':stage,'source_commit':source_commit,'source_archive_sha256':digest(archive),
        'imported_raw_files_sha256':files,'test_outcome_files_opened_by_importer':stage=='full',
        'existing_raw_bytes_unchanged':True,'importer_source_sha256':digest(__file__)}
    immutable_write(destination/('ARCHIVE_'+stage.upper()+'_SEAL.json'),(json.dumps(seal,indent=2,sort_keys=True)+'\n').encode())
    return seal


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','destination','run-prefix','source-commit'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--stage',choices=('training','choices','full'),required=True);args=parser.parse_args()
    seal=import_archive(args.archive,args.destination,args.run_prefix,args.source_commit,args.stage)
    print(json.dumps({'stage':args.stage,'files_imported':len(seal['imported_raw_files_sha256']),
                      'held_out_outcomes_opened':seal['test_outcome_files_opened_by_importer']}))


if __name__=='__main__':main()
