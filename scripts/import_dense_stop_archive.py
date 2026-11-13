"""Seal immutable models/choices before importing generated test outcomes."""
from pathlib import Path,PurePosixPath
import argparse,hashlib,json,subprocess,tarfile
from scripts.audit_compare_study import digest,require
from scripts.import_advantage_archive import accepted,seal_paths

PREFIX='outputs/dense-stop/'


def import_archive(private,public,stage,seal_commit=None,*,prefix=PREFIX):
    private,public=Path(private),Path(public);public.mkdir(parents=True,exist_ok=True)
    completed=json.loads((private/'completed.json').read_text());archive=private/'results.tar.gz'
    require(completed['raw_answers_not_inspected'] is True and digest(archive)==completed['archive_sha256'],'Opaque archive changed')
    require(stage in ('seal','full'),'Unknown import phase')
    if stage=='full':
        require(seal_commit,'Push model/decision seal before unblinding')
        previous=public/'IMPORT_SEAL.json'
        require(previous.is_file(),'Import the seal before opening outcomes')
        seal=json.loads(previous.read_text())
        require(seal['stage']=='seal' and not seal['test_outcomes_opened']
            and seal['archive_sha256']==digest(archive),'Wrong first-stage archive seal')
        if seal.get('test_measurement_present') or any(n.startswith('test/') for n in seal['imported_raw_sha256']):
            require(all((public/'run'/p).is_file() for p in ('MODEL_FREEZE.json','EVALUATION_LOCK.json','model/PRIMARY_LOCK.json'))
                and any((public/'run'/p).is_file() for p in ('model/head.json','model/final/controller.json')),
                'Missing pretest model or evaluation freeze')
        remote=subprocess.check_output(['git','ls-remote','origin','refs/heads/panfeng-jiang'],text=True).split()[0]
        require(remote==seal_commit,'Choice seal must be pushed branch head')
        for p in seal_paths(public):
            data=subprocess.check_output(['git','show',seal_commit+':'+p.as_posix()])
            require(hashlib.sha256(data).hexdigest()==digest(p),'Sealed model/decision changed')
    root=public/'run';root.mkdir(exist_ok=True);hashes={};test_present=False
    with tarfile.open(archive) as incoming:
        for member in incoming:
            if member.isdir():continue
            require(member.isfile() and member.name.startswith(prefix),'Unexpected archive member')
            name=member.name[len(prefix):];parts=PurePosixPath(name)
            require(name and not parts.is_absolute() and '..' not in parts.parts,'Unsafe archive path')
            test_present|=name.startswith('test/')
            if not accepted(name,stage):continue
            data=incoming.extractfile(member).read();target=root/name;target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():require(target.read_bytes()==data,'Do not overwrite raw evidence')
            else:target.write_bytes(data)
            hashes[name]=digest(target)
    source=public/'EXECUTED_SOURCE_COMMIT';value=completed['source_commit']+'\n'
    if source.exists():require(source.read_text()==value,'Executed source changed')
    else:source.write_text(value)
    proof=dict(stage=stage,source_commit=completed['source_commit'],archive_sha256=digest(archive),
        imported_raw_sha256=hashes,choice_seal_commit=seal_commit,test_outcomes_opened=stage=='full',test_measurement_present=test_present)
    (public/('IMPORT_'+stage.upper()+'.json')).write_text(json.dumps(proof,indent=2)+'\n');return proof


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('private','public','stage'):p.add_argument('--'+k,required=True)
    p.add_argument('--seal-commit');p.add_argument('--prefix',default=PREFIX);a=p.parse_args();r=import_archive(a.private,a.public,a.stage,a.seal_commit,prefix=a.prefix)
    print(json.dumps({'stage':a.stage,'files':len(r['imported_raw_sha256'])}))
