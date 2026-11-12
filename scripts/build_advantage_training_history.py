"""Extend the verified training-location history without rewriting prior stages."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.advantage_design import ART, ENCODER, PREVIOUS
from scripts.audit_compare_study import digest, require


def build(public):
    public = Path(public)
    old_path = PREVIOUS/'TRAINING_HISTORY.json'
    previous = json.loads(old_path.read_text())
    allocation = json.loads((public/'FINAL_ALLOCATION.json').read_text())
    audit = json.loads((public/'AUDIT.json').read_text())
    primary = json.loads((public/'run/model/PRIMARY_LOCK.json').read_text())
    price = json.loads((public/'ACTIVE_PRICE.json').read_text())
    require(audit['status'] == 'passed' and not primary['solver_modified']
        and not primary['upstream_encoder_modified'] and not primary['fresh_outcomes_used']
        and allocation['status'] == 'closed_gpu_stopped_archive_verified',
        'Require audited fitting and closed allocation evidence')
    for record in previous['records']:
        require(record['allocation_record_sha256'] == digest(public.parent/record['artifact']/'FINAL_ALLOCATION.json'),
                'Historical allocation evidence changed')
    n = primary['new_training_questions']
    record = dict(stage='Stop-relative Advantage VoC', artifact=public.name,
        training_kind='Frozen previous LoRA encoder; new stop-relative gain/token heads fitted on cloud CPU after GPU feature extraction. No new backbone or LoRA gradients.',
        fitting_questions=640+n, new_fitting_questions=n,
        old_fitting_weight=.25, new_fitting_weight=1., head_kind=primary['primary_kind'],
        head_candidates=len(primary['model_kinds']), new_question_folds=4,
        cloud='Google Cloud', region=price['region'], zone=allocation['zone'],
        gpu=price['gpu_model'], machine=price['machine_type'], solver='Qwen/Qwen3-0.6B',
        solver_frozen=True, upstream_encoder_frozen=True,
        upstream_weights_sha256=digest(ENCODER/'adapter_and_head.safetensors'),
        provider_start_utc=allocation['provider_start_utc'],
        provider_stop_utc=allocation['provider_stop_utc'],
        allocation_record_sha256=digest(public/'FINAL_ALLOCATION.json'),
        phase_source_commit=primary['phase_source_commit'],
        official_test_questions=audit['test']['questions'],
        incremental_conservative_planning_usd=allocation['closed_incremental_conservative_planning_usd'])
    return dict(source='Provider allocation/price records and audited fitting metadata. Local Mac CPU handles development prototypes, reproducibility checks, analysis and scientific plotting. GPU capacity requests are not training runs.',
        previous_history_sha256=digest(old_path), source_sha256=digest(__file__),
        answering_model_training='All listed stages freeze Qwen3-0.6B; earlier LoRA optimization concerns only the small controller. This stage freezes that LoRA too.',
        records=previous['records']+[record])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--public', default=str(ART))
    args = parser.parse_args()
    report = build(args.public)
    (Path(args.public)/'TRAINING_HISTORY.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(stages=len(report['records']), latest=report['records'][-1]['stage'])))
