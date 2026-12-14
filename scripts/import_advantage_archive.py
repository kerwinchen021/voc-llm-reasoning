"""Immutable pilot import; seal choices/weights before opening smoke outcomes."""
from __future__ import annotations
import argparse
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
from scripts.audit_compare_study import digest, require

PREFIX = 'outputs/advantage-voc/'


def accepted(name, stage):
    if stage == 'full': return True
    if name == 'test.log': return False
    if name.startswith('test/') and name.endswith('/batches.jsonl'): return False
    return True


def seal_paths(public):
    public = Path(public); root = public/'run'
    paths = [public/'EXECUTED_SOURCE_COMMIT', root/'MODEL_FREEZE.json', root/'EVALUATION_LOCK.json']
    paths += [p for p in (root/'SOURCE_AMENDMENT.json',root/'SOURCE_DEPLOYED.json',root/'SOURCE_AMENDMENT_2.json',root/'SOURCE_DEPLOYED_2.json',root/'REPLICATION_ENTRYPOINT.json') if p.exists()]
    paths += list((root/'model').rglob('*'))
    paths += list((root/'test').rglob('states.jsonl'))
    paths += list((root/'test').rglob('features.npy'))
    if (root/'test/manifest.json').exists(): paths.append(root/'test/manifest.json')
    return sorted(p for p in paths if p.is_file())


def import_archive(private, public, stage, seal_commit=None, *, prefix=PREFIX):
    private, public = Path(private), Path(public); public.mkdir(parents=True, exist_ok=True)
    complete = json.loads((private/'completed.json').read_text()); archive = private/'results.tar.gz'
    require(complete['fresh_test_outcomes_inspected'] is False and digest(archive) == complete['archive_sha256'], 'Opaque archive changed')
    if stage == 'full':
        require(seal_commit, 'Commit and push all choices before opening smoke outcomes')
        remote = subprocess.check_output(['git', 'ls-remote', 'origin', 'refs/heads/panfeng-jiang'], text=True).split()[0]
        require(remote == seal_commit, 'Choice seal must be the pushed branch head')
        for p in seal_paths(public):
            saved = subprocess.check_output(['git', 'show', seal_commit+':'+p.as_posix()])
            import hashlib
            require(hashlib.sha256(saved).hexdigest() == digest(p), 'Choice-sealed bytes changed')
    root = public/'run'; root.mkdir(exist_ok=True); imported = {}
    with tarfile.open(archive) as source:
        for member in source:
            if member.isdir(): continue
            require(member.isfile() and member.name.startswith(prefix), 'Unexpected archive member')
            name = member.name[len(prefix):]; parts = PurePosixPath(name)
            require(not parts.is_absolute() and '..' not in parts.parts and name, 'Unsafe archive path')
            if not accepted(name, stage): continue
            data = source.extractfile(member).read(); target = root/name; target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists(): require(target.read_bytes() == data, 'Never overwrite an imported raw result')
            else: target.write_bytes(data)
            imported[name] = digest(target)
    commit_path = public/'EXECUTED_SOURCE_COMMIT'
    text = complete['source_commit']+'\n'
    if commit_path.exists(): require(commit_path.read_text() == text, 'Executed commit changed')
    else: commit_path.write_text(text)
    proof = {'stage': stage, 'source_commit': complete['source_commit'], 'archive_sha256': digest(archive),
        'imported_raw_sha256': imported, 'choice_seal_commit': seal_commit,
        'test_outcomes_opened': stage == 'full'}
    (public/('IMPORT_'+stage.upper()+'.json')).write_text(json.dumps(proof, indent=2)+'\n'); return proof


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for n in ('private', 'public', 'stage'): p.add_argument('--'+n, required=True)
    p.add_argument('--seal-commit'); p.add_argument('--prefix',default=PREFIX); a = p.parse_args()
    r = import_archive(a.private, a.public, a.stage, a.seal_commit,prefix=a.prefix)
    print(json.dumps({'stage': a.stage, 'imported_files': len(r['imported_raw_sha256'])}))
