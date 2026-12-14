"""Score-blind supplementary sample planning using metadata and spent VM time.

This module deliberately reads only named JSON metadata members, never states,
rollouts, correctness labels or summary.json from the primary test archive.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import tarfile


def choose_extension_count(primary_wall_s, remaining_seconds):
    if not all(type(x) in (int,float) and math.isfinite(x) and x>0
               for x in (primary_wall_s,remaining_seconds)):
        raise ValueError('Expected positive finite runtime metadata')
    return next((n for n in (150,100,50)
                 if n/50*1.25*primary_wall_s+1800<=remaining_seconds),0)


def plan(previous_result, remaining_seconds, seal_path):
    seal=json.loads(Path(seal_path).read_text())
    root='outputs/gain-study-001/'
    with tarfile.open(Path(previous_result)/'results.tar.gz') as archive:
        def read(name):
            raw=archive.extractfile(root+name).read()
            return raw, json.loads(raw)
        _,completed=read('completed.json')
        freeze_raw,freeze=read('frozen_policy_registry.json')
        _,registry=read('models/registry.json')
        manifest_raw,manifest=read('comparison/manifest.json')
    if (completed['status']!='complete' or completed['test_questions']!=50 or
            manifest['purpose']!='compare' or manifest['status']!='complete' or
            manifest['fixture_only'] or manifest['counts']['states']!=50 or
            manifest['counts']['checkpoint_errors'] or manifest['counts']['rollout_errors']):
        raise ValueError('Primary study is not a complete error-free 50-question run')
    if (manifest['source_sha256']!=seal['executed_package_source_sha256'] or
            freeze['models']!=seal['models'] or registry['models']!=seal['models'] or
            hashlib.sha256(freeze_raw).hexdigest()!=seal['frozen_policy_registry_sha256'] or
            manifest['dataset']['ids']!=seal['primary_test_ids']):
        raise ValueError('Primary source, model or membership seal changed')
    if manifest['frozen_models']['SelfAssess_lambda_0.1']!=seal['self_assessment_protocol']:
        raise ValueError('Self-assessment protocol changed')
    observed=[m['sha256'] for name,m in manifest['frozen_models'].items() if name!='SelfAssess_lambda_0.1']
    if sorted(observed)!=sorted(seal['models'].values()):
        raise ValueError('Executed primary models differ from frozen artifacts')
    n=choose_extension_count(manifest['comparison_wall_s'],remaining_seconds)
    if not n:
        raise ValueError('No complete supplementary cohort fits remaining protected budget; do not start GPU')
    return {'supplementary':True,'primary_endpoint_unchanged':True,'questions':n,
        'primary_comparison_wall_s':manifest['comparison_wall_s'],
        'remaining_cloud_guard_seconds':remaining_seconds,
        'planning_required_seconds':n/50*1.25*manifest['comparison_wall_s']+1800,
        'test_ids_in_bank_order':seal['reserved_extension_ids_in_order'][:n],
        'primary_manifest_sha256':hashlib.sha256(manifest_raw).hexdigest(),
        'pre_unblinding_seal_sha256':hashlib.sha256(Path(seal_path).read_bytes()).hexdigest(),
        'test_scores_read':False,
        'note':'Supplementary sample count uses only completed primary metadata and remaining cumulative VM allowance. Original 50-question primary endpoint stays separate.'}
