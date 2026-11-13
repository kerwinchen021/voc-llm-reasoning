"""Read-only equality of the delivered source/input index and its pushed Git tree."""
from pathlib import Path
import argparse,hashlib,io,json,subprocess,tarfile
from scripts.audit_compare_study import digest,require


def verify(public):
    public=Path(public);manifest=json.loads((public/'SOURCE_BUNDLE.json').read_text());commit=(public/'EXECUTED_SOURCE_COMMIT').read_text().strip()
    require(commit==manifest['source_commit'],'Executed source differs from delivered archive')
    expected=manifest['file_sha256'];require(bool(expected),'Missing source/input index')
    raw=subprocess.check_output(['git','archive','--format=tar',commit,*sorted(expected)])
    actual={}
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        for member in archive:
            if member.isdir():continue
            require(member.isfile(),'Nonregular Git source member');actual[member.name]=hashlib.sha256(archive.extractfile(member).read()).hexdigest()
    require(actual==expected,'Delivered source or frozen input differs from the executed Git tree')
    return dict(status='passed',executed_commit=commit,source_and_input_files=len(expected),source_bundle_manifest_sha256=digest(public/'SOURCE_BUNDLE.json'),
        source_archive_sha256=manifest['archive_sha256'],gpu_encoder_rerun=False,
        scope='All files in the delivered source/input index match the pushed executed Git tree. This is source provenance, not a re-execution of the GPU kernel or independent invoice audit.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--public',required=True);p.add_argument('--output',required=True);a=p.parse_args();r=verify(a.public)
    Path(a.output).write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
