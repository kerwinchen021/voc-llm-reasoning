"""The unchanged three resource estimands for the separate LoRA confirmation bank."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from scripts.analyze_joint_v2 import analyze
from scripts.audit_compare_study import digest
from scripts.lora_study_design import configurations


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('audit','root','output'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--samples',type=int,default=10000);a=parser.parse_args()
    report=analyze(a.audit,a.root,a.samples,configurations_fn=configurations,candidate_label='LoRA VoC')
    report.update(orchestration_source_sha256=digest(__file__),configuration_source_sha256=digest('scripts/lora_study_design.py'),
        cohort_scope='Separate prospective LoRA confirmation bank; no points from previous question cohorts pooled into its frontier.')
    with Path(a.output).open('x') as h:h.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report['primary_direct_contrast']))
