"""Metadata-only resource-grid planning within the unchanged cumulative guard."""
from __future__ import annotations

from datetime import datetime,timezone
import json
import math
import os
from pathlib import Path

from scripts import run_gain_study as runner
from scripts.audit_compare_study import digest,require


ROOT=Path('outputs/resource-study-001')
MODELS=Path('examples/cohorts/cost-latency-20261109/manifest.json')


def add_four_b(seconds_1p7b,remaining):
    require(math.isfinite(seconds_1p7b) and seconds_1p7b>0 and math.isfinite(remaining) and remaining>=0,
            'Invalid runtime-only 4B planning inputs')
    needed=2.75*seconds_1p7b+1500
    return {'run':remaining>=needed,'minimum_seconds':needed,'remaining_seconds':remaining,
            'basis':'2.75 times measured1.7B pilot wall plus900 setup and600 reserve; no scores read'}


def extension(pilot_walls,remaining):
    require(pilot_walls and all(math.isfinite(v) and v>0 for v in pilot_walls.values()) and
            math.isfinite(remaining) and remaining>=0,'Invalid runtime-only extension inputs')
    # Additional eight-question blocks at a1.4 runtime multiplier, plus another
    # loading/setup allowance for every selected backbone and archive reserve.
    estimates={n:1.4*sum(pilot_walls.values())*((n-8)/8)+300*len(pilot_walls)+600 for n in (24,16)}
    total=next((n for n in (24,16) if estimates[n]<=remaining),8)
    return {'total_questions':total,'extension':{24:'extension16',16:'extension8',8:None}[total],
            'estimated_additional_seconds':0 if total==8 else estimates[total],
            'remaining_seconds':remaining,'pilot_wall_seconds':pilot_walls,
            'basis':'Only elapsed times and completed status; no accuracy/answers read'}


def main():
    ROOT.mkdir(parents=True,exist_ok=False);runner.ROOT=ROOT
    python='/opt/voc-pilot/.venv-vllm0112/bin/python'
    os.environ['PATH']=str(Path(python).parent)+os.pathsep+os.environ['PATH']
    os.environ['VLLM_NO_USAGE_STATS']='1';os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
    registry=json.loads(MODELS.read_text())
    for path,sha in registry['config_sha256'].items():require(digest(path)==sha,'Registered resource config changed')
    for name,sha in registry['cohort_sha256'].items():require(digest(MODELS.parent/name)==sha,'Registered resource cohort changed')
    runner.write('resource-plan.json',{'stage':'runtime_only_pilots_before_any_score_inspection',
        'initial_backbones':['0p6b','1p7b'],'initial_questions':8,'conditional_4b':True,
        'registered_cohort_sha256':digest(MODELS),'accuracy_used_for_planning':False,
        'project_total_limit_usd':int(os.environ.get('VOC_PROJECT_TOTAL_LIMIT_USD','30')),
        'prior_rounded_seconds':int(os.environ['VOC_PRIOR_GPU_SECONDS']),
        'inference_core_unchanged':True})
    def measure(slug,part,seconds):
        flags=[]
        if slug=='0p6b':flags=['--original-model','artifacts/budget-large-20261109/run/controller.json',
                             '--secondary-model','artifacts/full-budget-selection-20261109/controller.json']
        destination=ROOT/(slug+'-'+part)
        runner.required('measure-'+slug+'-'+part,[python,'-u','-m','scripts.measure_cost_latency',
            '--config',f'configs/cost_latency_{slug}_{part}.json','--output',str(destination),*flags],seconds)
        m=json.loads((destination/'manifest.json').read_text())
        require(m['status']=='complete' and m['counts']['errors']==0,'Incomplete pilot; preserve without selection')
        return m['wall_s']
    def download(slug):
        model=next(m for m in registry['models'] if m['slug']==slug)
        code='from huggingface_hub import snapshot_download; snapshot_download('+repr(model['model_id'])+', revision='+repr(model['revision'])+')'
        runner.required('download-'+slug,[python,'-c',code],min(900,runner.remaining()-2400))
    walls={}
    # The complete model grid is not claimed until both initial pilots finish.
    require(runner.remaining()>=6000,'Insufficient protected time for two backbone pilots')
    walls['0p6b']=measure('0p6b','pilot8',min(2700,runner.remaining()-3300))
    download('1p7b')
    walls['1p7b']=measure('1p7b','pilot8',min(4200,runner.remaining()-900))
    four=add_four_b(walls['1p7b'],runner.remaining());runner.write('4b-time-only-decision.json',four)
    if four['run']:
        download('4b')
        walls['4b']=measure('4b','pilot8',min(2.75*walls['1p7b']+300,runner.remaining()-600))
    chosen=extension(walls,runner.remaining());runner.write('extension-time-only-decision.json',chosen)
    if chosen['extension']:
        selected=list(walls)
        # Each selected backbone receives the same frozen additional cohort.
        # A failure preserves the completed pilot stage and failed extension;
        # it is never replaced or selectively included by accuracy.
        for index,slug in enumerate(selected):
            predicted=1.4*walls[slug]*((chosen['total_questions']-8)/8)+300
            reserve=sum(1.4*walls[s]*((chosen['total_questions']-8)/8)+300 for s in selected[index+1:])+600
            measure(slug,chosen['extension'],min(predicted,runner.remaining()-reserve))
    runner.write('completed.json',{'status':'complete','models':list(walls),
        'questions_per_configuration':chosen['total_questions'],'pilot_wall_seconds':walls,
        'scores_read_for_planning':False,'finished_at_utc':datetime.now(timezone.utc).isoformat()})
    print('RESOURCE_GRID_COMPLETE; preserve raw data, archive and stop VM.',flush=True)


if __name__=='__main__':main()
