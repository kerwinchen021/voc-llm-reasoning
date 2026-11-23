"""Check phase-two resume, source binding, and the actual old-question Torch receipt."""
import hashlib
import importlib.abc
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch


class NoMLX(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path,target=None):
        if fullname.split('.')[0] in ('mlx','mlx_lm'):
            raise RuntimeError("Unexpected Apple-only backend: "+fullname)


def verify(folder,model,study):
    sys.path[:0]=[str(folder),str(folder/"base")]
    sys.meta_path.insert(0,NoMLX())
    from run_action_training_phase2 import run,checked_source
    source=study/"torch-old-smoke";out=study/"torch-repair-old-smoke"
    def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    before=digest(out/"AUDIT.json")
    with patch('run_action_training_phase2.TorchVoCBackend',side_effect=AssertionError("Unexpected inference on resume")):
        run(folder,model,source,out,True)
    assert before==digest(out/"AUDIT.json")
    for violation in ('smoke_as_training','changed_receipt','incomplete_manifest'):
        with TemporaryDirectory() as d:
            parent=Path(d)/'input';shutil.copytree(source,parent)
            if violation=='changed_receipt':
                f=next((parent/'batches').glob('*.json'));f.write_bytes(f.read_bytes()+b' ')
            if violation=='incomplete_manifest':
                f=parent/'manifest.json';m=json.loads(f.read_text());m['status']='running';f.write_text(json.dumps(m))
            try:checked_source(folder,parent,violation!='smoke_as_training')
            except AssertionError:pass
            else:raise AssertionError(violation)
    outcome=json.loads((out/'AUDIT.json').read_text())['by_seed']['103303']
    assert outcome['generated']==outcome['first_generated']+outcome['additional_generated']
    assert outcome['total']==outcome['generated']+outcome['first_submitted']+outcome['additional_submitted']
    record=dict(status='prepared_waiting_for_phase1',device_tested='cpu',additional_gpu_minutes_reserved=0,actual_gpu_states=0,
        phase1_queue='https://app.notion.com/p/420dffaee8d881ea9a98ebbf82f635be',
        addon_sha256=digest(study/'panfeng-action-training-phase2-addon.zip'),unchanged_phase1_zip_sha256=digest(study/'panfeng-action-training-phase1.zip'),
        cpu_audit_sha256=before,registered_repair_sha256=digest(folder/'run_short_draft_repair.py'),verifier_sha256=digest(Path(__file__)),
        verified=['resume_without_backend_or_MLX','changed_receipt_rejected','incomplete_manifest_rejected','cpu_smoke_as_training_rejected','same_source_seed_and_roster','separate_measured_charges'],
        cpu_smoke=outcome,run='After the verified 32-batch CUDA first phase, unpack the add-on alongside the unchanged phase-one package. From that directory set CUDA_VISIBLE_DEVICES to the single leased card and use sh phase2.sh MODEL_DIR COMPLETED_PHASE1_OUTPUT PHASE2_OUTPUT.',
        scope='No remote upload or additional reservation. Estimate after measuring eligibility on actual first-phase results.')
    (study/'PHASE2_TRANSPORT.json').write_text(json.dumps(record,indent=2)+'\n')
    print('Verified source, accounting, resume, and three rejection cases.')


if __name__=='__main__':verify(*(Path(s).resolve() for s in sys.argv[1:]))
