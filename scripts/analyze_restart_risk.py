"""The three registered resource comparisons on fresh64 questions only."""
import argparse,json
from pathlib import Path
from scripts.analyze_joint_v2 import analyze
from scripts.restart_risk_design import configurations
from scripts.audit_compare_study import digest

def analysis_configurations():return [{**c,'family':'action'} if c.get('action_id') else c for c in configurations()]

if __name__=='__main__':
 p=argparse.ArgumentParser()
 for name in ('audit','root','output'):p.add_argument('--'+name,required=True)
 p.add_argument('--samples',type=int,default=10000);a=p.parse_args()
 r=analyze(a.audit,a.root,a.samples,analysis_configurations,'Risk-aware VoC',evaluation_directory='test64')
 r.update(registered_restart_risk=True,orchestration_source_sha256=digest(__file__),cohort_scope='Fresh64 train-split-held-out questions; eight common blocks and one serving repeat. No previous cohort pooling or prior-paper comparison.')
 Path(a.output).write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print(json.dumps(r['primary_direct_contrast']))
