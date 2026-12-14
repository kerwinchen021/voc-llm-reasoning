"""Paired official-test resource comparison; no previous cohort pooling."""
import argparse,json
from pathlib import Path
from scripts.analyze_joint_v2 import analyze
from scripts.advantage_design import configurations
from scripts.audit_compare_study import digest


def analysis_configurations():
    return [{**c,'family':'action'} if c.get('action_id') else c for c in configurations()]


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('audit','root','output'):p.add_argument('--'+k,required=True)
    p.add_argument('--samples',type=int,default=10000);a=p.parse_args()
    r=analyze(a.audit,a.root,a.samples,analysis_configurations,'Advantage VoC',evaluation_directory='test')
    r.update(registered_advantage_voc=True,orchestration_source_sha256=digest(__file__),
        cohort_scope='Unused official GSM8K test questions only; no previous train-held-out cohorts pooled.')
    Path(a.output).write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    print(json.dumps(r['primary_direct_contrast']))
