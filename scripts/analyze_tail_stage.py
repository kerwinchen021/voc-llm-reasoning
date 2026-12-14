"""Three requested views for an explicitly small exploratory32-question pilot."""
import argparse
import json
from pathlib import Path
from scripts.analyze_joint_v2 import analyze
from scripts.audit_compare_study import digest
from scripts.tail_stage_design import configurations


def analysis_configurations():
    # Fixed Verify is an action control, not a continuation-budget slice fit.
    return [{**c, 'family': 'action'} if c.get('action_id') else c for c in configurations()]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('audit', 'root', 'output'): parser.add_argument('--'+name, required=True)
    parser.add_argument('--samples', type=int, default=10000); a = parser.parse_args()
    report = analyze(a.audit, a.root, a.samples, analysis_configurations, 'Tail VoC pilot',
        evaluation_directory='smoke32', exploratory_pilot=True)
    report.update(orchestration_source_sha256=digest(__file__),
        cohort_scope='Thirty-two fresh train-split-held-out questions; four shared blocks. Development pilot only; never pooled with prior cohorts.')
    Path(a.output).write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report['primary_direct_contrast']))
