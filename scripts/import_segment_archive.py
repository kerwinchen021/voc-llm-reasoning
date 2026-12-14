"""Stage immutable recovery/resource records without opening outcome files early."""
from __future__ import annotations

import argparse
import json
from pathlib import Path,PurePosixPath
import tarfile

from scripts.audit_compare_study import digest,require
from scripts.import_budget_archive import immutable_write


def selected(path,stage):
    name=path.name
    metadata=name in ('manifest.json','completed.json','resource-plan.json','4b-time-only-decision.json',
        'extension-time-only-decision.json','current_phase.json','exit_code.txt','finished_at.txt') or name.endswith('-phase.json')
    return metadata or name=='states.jsonl' or (stage=='full' and name in ('rollouts.jsonl','batches.jsonl','errors.jsonl'))


def import_archive(archive,destination,prefix,stage):
    archive=Path(archive);destination=Path(destination);prefix=PurePosixPath(prefix)
    require(stage in ('choices','full') and not prefix.is_absolute() and '..' not in prefix.parts,'Invalid import stage/prefix')
    imported={};seen=set()
    with tarfile.open(archive) as source:
        for member in source:
            path=PurePosixPath(member.name)
            require(not path.is_absolute() and '..' not in path.parts,'Unsafe archive member')
            if member.isdir():continue
            require(member.isfile() and path.is_relative_to(prefix),'Unexpected archive type or prefix')
            relative=path.relative_to(prefix)
            require(relative.as_posix() not in seen,'Duplicate archive member');seen.add(relative.as_posix())
            if not selected(relative,stage):continue
            payload=source.extractfile(member).read();immutable_write(destination/relative,payload)
            imported[relative.as_posix()]=digest(destination/relative)
    require(imported and any(n.endswith('states.jsonl') for n in imported),'No saved causal-state records')
    report={'stage':stage,'archive_sha256':digest(archive),'imported_sha256':imported,
        'outcome_files_opened':stage=='full','existing_bytes_unchanged':True,'source_sha256':digest(__file__)}
    immutable_write(destination/('IMPORT_'+stage.upper()+'.json'),(json.dumps(report,indent=2)+'\n').encode())
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','destination','prefix'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--stage',choices=('choices','full'),required=True);args=parser.parse_args()
    report=import_archive(args.archive,args.destination,args.prefix,args.stage)
    print(json.dumps({'stage':report['stage'],'files':len(report['imported_sha256']),
                      'outcomes_opened':report['outcome_files_opened']}))


if __name__=='__main__':main()
