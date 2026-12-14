"""Verify exact frozen model/choice bytes on the user's pushed branch."""
from pathlib import Path
import argparse,hashlib,json,subprocess
from scripts.audit_compare_study import digest,require
from scripts.global_gpu_search import utcnow
from scripts.import_advantage_archive import seal_paths


def verify(public,commit):
    public=Path(public)
    require(len(commit)==40 and subprocess.check_output(['git','branch','--show-current'],text=True).strip()=='panfeng-jiang',
        'Require full commit on the user branch')
    remote=subprocess.check_output(['git','ls-remote','origin','refs/heads/panfeng-jiang'],text=True).split()[0]
    require(remote==commit,'Backup verification requires pushed branch head')
    paths=seal_paths(public)
    for name in ('AUDIT.json','IMPORT_FULL.json','FINAL_ALLOCATION.json','EXPORT_VALIDATION.json'):
        paths.append(public/name)
    registry=Path('examples/cohorts/frozen-dense-confirm-20261113/manifest.json')
    reg=json.loads(registry.read_text());paths.append(registry)
    paths.extend(Path(p) for p in reg['frozen_policy_input_sha256'])
    paths=sorted(set(paths));hashes={}
    for p in paths:
        require(p.is_file(),'Missing model or backup evidence: '+str(p))
        require(hashlib.sha256(subprocess.check_output(['git','show',commit+':'+p.as_posix()])).hexdigest()==digest(p),
            'Model/choice/evidence not preserved on pushed branch: '+str(p))
        hashes[p.as_posix()]=digest(p)
    require(json.loads((public/'AUDIT.json').read_text())['frozen_model_inputs_unchanged'],
        'Frozen-model identity was not audited')
    return dict(status='passed',verified_at_utc=utcnow(),results_pushed_commit=commit,
        frozen_model_and_choice_files=len(seal_paths(public)),shared_frozen_dependencies=len(reg['frozen_policy_input_sha256']),
        source_sha256=digest(__file__),files_sha256=hashes,new_controller_trained=False,
        scope='Every frozen model, pre-outcome choice, shared frozen dependency and named result evidence is byte-identical on pushed panfeng-jiang. Backbone weights remain pinned external dependencies, not vendored into Git.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--public',required=True);p.add_argument('--commit',required=True);a=p.parse_args()
    r=verify(a.public,a.commit);(Path(a.public)/'MODEL_BACKUP_VERIFIED.json').write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps({k:r[k] for k in ('status','frozen_model_and_choice_files','shared_frozen_dependencies')}))
