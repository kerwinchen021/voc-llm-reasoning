"""Metadata-only planning for the preregistered frozen-B tail50 supplement."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tarfile

from scripts.audit_compare_study import digest,require
from voc_controller.pipeline import read_jsonl

BANK=Path('examples/cohorts/budget-large-20261109/test200.jsonl')
MODELS=Path('artifacts/budget-large-20261109/run')


def plan(previous,maximum,model_root=MODELS):
    previous=Path(previous);archive=previous/'results.tar.gz';model_root=Path(model_root)
    with tarfile.open(archive) as incoming:
        def metadata(name):
            member=incoming.getmember('outputs/budget-large-001/'+name)
            require(member.isfile(),'Expected regular primary metadata')
            return incoming.extractfile(member).read()
        m=json.loads(metadata('evaluation/manifest.json'));frozen_bytes=metadata('frozen-evaluation-plan.json')
        frozen=json.loads(frozen_bytes);completed=json.loads(metadata('completed.json'))
    require(completed['status']=='complete' and m['status']=='complete' and
            m['purpose']=='budget_evaluate' and m['fixture_only'] is False,'Primary incomplete/fixture; no extension')
    n=frozen['test_questions']
    if n!=150:return {'run':False,'reason':'Primary bank complete or extension condition not met','primary_questions':n}
    require(completed['test_questions']==m['counts']['states']==150 and
            m['counts']['checkpoint_errors']==m['counts']['rollout_errors']==0,'Primary counts/errors changed')
    models={name:digest(model_root/name) for name in ('controller.json','budget-blind.json')}
    require(models==frozen['models'],'Supplement must reuse exact primary model bytes')
    require(digest(model_root/'frozen-evaluation-plan.json')==hashlib.sha256(frozen_bytes).hexdigest(),
            'Primary plan changed')
    saved=json.loads((model_root/'frozen-evaluation-plan.json').read_text())
    require(saved==frozen and saved['bank_sha256']==digest(BANK),'Primary registered plan/bank changed')
    bank=read_jsonl(BANK)
    require(frozen['planned_ids_before_seed42_shuffle']==[r['id'] for r in bank[:150]],'Primary bank membership changed')
    seconds=1.25*m['wall_s']/150+10
    result={'run':maximum>=50*seconds+1500,'reason':'Residual time only; no answers/correctness read',
        'primary_questions':150,'test_questions':50,'bank_offset':150,
        'planned_ids_before_seed42_shuffle':[r['id'] for r in bank[150:200]],
        'models':models,'primary_plan_sha256':digest(model_root/'frozen-evaluation-plan.json'),
        'bank_sha256':digest(BANK),'planning_seconds_per_question':seconds,
        'minimum_cloud_seconds':50*seconds+1500,'available_cloud_seconds':maximum,
        'primary_archive_sha256':digest(archive),'primary_solo_wall_s':m['wall_s'],
        'primary_scores_read':False,'protocol':'docs/BUDGET_SUPPLEMENT_PROTOCOL.md'}
    if not result['run']:result['reason']='Insufficient residual time; primary endpoint preserved'
    require(m['frozen_controller_sha256']==models['controller.json'] and
            m['frozen_blind_sha256']==models['budget-blind.json'],'Primary evaluation model seal changed')
    return result
