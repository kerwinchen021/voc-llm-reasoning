"""Check all registered observations, numeric exports and inspected figures."""
from pathlib import Path
import argparse,csv,json,xml.etree.ElementTree as ET
from PIL import Image
from scripts.audit_compare_study import digest,require
from scripts.frozen_dense_confirmation import PRIMARY,REGISTRY


STEMS=('figures/01-equal-accuracy','figures/02-equal-resources',
    'figures/03-measured-cost-support','curve-fits/04-descriptive-token-curves',
    'batch-clocks/05-batch-clock-breakdown','joint-surfaces/06-joint-token-time',
    'joint-surfaces/07-joint-gpu-time','tail-trace/08-per-block-tail')


def check_rows(path,expected,complex_json=True):
    with path.open() as f:rows=list(csv.DictReader(f))
    require(len(rows)==len(expected),'Numeric export lost observations: '+str(path))
    for row,source in zip(rows,expected):
        require(set(row)==set(source),'Export fields changed')
        for k,v in source.items():
            if isinstance(v,(dict,list)) and complex_json:
                require(json.loads(row[k])==v,'Exported interval/list differs')
            elif isinstance(v,(int,float)) and not isinstance(v,bool):
                require(abs(float(row[k])-v)<=1e-12*max(1.,abs(v)),'Exported number differs')
            else:require(row[k]==('' if v is None else str(v)),'Exported label differs')


def validate(public,visual_qa_confirmed=False):
    public=Path(public);read=lambda n:json.loads((public/n).read_text())
    audit,a,imported=[read(p) for p in ('AUDIT.json','analysis/ANALYSIS.json','IMPORT_FULL.json')]
    reg=json.loads(REGISTRY.read_text());ids={c['configuration_id'] for c in reg['configurations']}
    ours={c['configuration_id'] for c in reg['configurations'] if c['family']=='dense_stop'}
    require(audit['status']=='passed' and a['status']=='complete' and a['questions']==audit['test']['questions']
        and a['questions']==read('run/EVALUATION_LOCK.json')['questions']
        and a['source_audit_sha256']==digest(public/'AUDIT.json')
        and a['bootstrap_draws']==10000 and not a['infeasible_resamples_dropped']
        and a['raw_means_used_for_gains'] and not a['fitted_values_used_for_advantage_metrics']
        and not a['observations_added'],'Require complete audited frozen study')
    require(len(ids)==19 and len(ours)==4 and len(ids-ours)==15
        and {p['configuration_id'] for p in a['points']}==ids
        and set(a['groups']['All baselines'])==ids-ours
        and set(a['groups']['Token VoC']+a['groups']['Joint VoC'])==ours
        and a['primary_direct_contrast']['candidate']==PRIMARY==reg['primary_configuration']
        and read('run/model/CONFIRMATION_LOCK.json')['primary_configuration']==PRIMARY,
        'A registered primary, candidate or control was changed')
    for name,sha in imported['imported_raw_sha256'].items():
        require(digest(public/'run'/name)==sha,'Raw evidence changed')
    for stem,key in [('equal-accuracy','equal_accuracy'),('equal-budget','equal_budget'),('joint-budget','joint_budget')]:
        check_rows(public/'analysis'/(stem+'.csv'),a[key])
    check_rows(public/'analysis/measurements.csv',a['points'],complex_json=False)
    contrasts=read('analysis/EXPLORATORY_CONTRASTS.json')
    require({r['candidate'] for r in contrasts['contrasts']}==ours
        and sum(r['registered_primary'] for r in contrasts['contrasts'])==1
        and sum(r['prespecified_secondary'] for r in contrasts['contrasts'])==3
        and not any(r['post_selection_scope'] for r in contrasts['contrasts'])
        and contrasts['prespecified_secondary_registry_sha256']==digest(REGISTRY)
        and contrasts['source_analysis_sha256']==digest(public/'analysis/ANALYSIS.json'),
        'Secondary comparisons lost their fixed roles')
    check_rows(public/'analysis/EXPLORATORY_CONTRASTS.csv',contrasts['contrasts'])
    provenance=read('figures/FIGURE_PROVENANCE.json')
    require(provenance['source_analysis_sha256']==digest(public/'analysis/ANALYSIS.json')
        and provenance['actual_measurements']==19 and not provenance['observations_added'],
        'Contour provenance changed')
    for name,sha in provenance['files'].items():require(digest(public/'figures'/name)==sha,'Scientific figure bytes changed')
    curves=read('curve-fits/CURVE_FITS.json')
    require(curves['curves']['Token VoC'] is None and curves['curves']['Joint VoC'] is None
        and not curves['used_for_reported_savings'] and not curves['cross_model_scaling_law_identified'],
        'Sparse candidate configurations were treated as a fitted law')
    clocks=read('batch-clocks/BATCH_CLOCKS.json')
    require(clocks['configuration_count']==19 and {r['configuration_id'] for r in clocks['rows']}==ids,
        'Batch clock export lost a configuration')
    check_rows(public/'batch-clocks/batch-clocks.csv',clocks['rows'])
    surfaces=read('joint-surfaces/SURFACES.json')
    require(surfaces['source_analysis_sha256']==digest(public/'analysis/ANALYSIS.json')
        and set(surfaces['candidates'])==ours and set(surfaces['controls'])==ids-ours
        and surfaces['resource_feasibility_and_accuracy_monotonicity_checked']
        and all(len(s['main_table_caps_checked'])==2 and not s['grid_is_new_observations']
            and not s['pointwise_significance_claim'] for s in surfaces['surfaces'].values()),
        'Joint-resource surfaces differ from the complete comparison tables')
    joint_proof=read('joint-surfaces/FIGURE_PROVENANCE.json')
    for name,sha in joint_proof['files'].items():require(digest(public/'joint-surfaces'/name)==sha,'Joint surface export changed')
    tails=read('tail-trace/TAIL_TRACE.json')
    require(tails['all_requests_retained'] and tails['questions_dropped']==0
        and len(tails['rows'])==19*a['blocks'],'Tail trace discarded an unfavorable request')
    check_rows(public/'tail-trace/all-blocks.csv',tails['rows'])
    tail_proof=read('tail-trace/FIGURE_PROVENANCE.json')
    for name,sha in tail_proof['files'].items():require(digest(public/'tail-trace'/name)==sha,'Tail trace export changed')
    images={}
    for stem in STEMS:
        png=public/(stem+'.png');svg=public/(stem+'.svg')
        with Image.open(png) as im:
            require(im.width>=2000 and im.height>=1000,'Scientific figure resolution too low')
            images[stem]=[im.width,im.height];im.verify()
        require(ET.parse(svg).getroot().tag.endswith('svg'),'Invalid vector figure')
    require(visual_qa_confirmed,'Inspect all eight PNGs before confirming visual QA')
    paths=[public/n for n in ('AUDIT.json','IMPORT_FULL.json','FINAL_ALLOCATION.json','SERVING_AGREEMENT.json','FORECAST_CHECK.json')]
    paths += [p for folder in ('analysis','figures','curve-fits','batch-clocks','joint-surfaces','tail-trace') for p in sorted((public/folder).iterdir()) if p.is_file()]
    return dict(status='passed',questions=a['questions'],actual_measured_configurations=19,
        candidate_count=4,baseline_count=15,primary_configuration=PRIMARY,primary_unchanged=True,
        raw_import_files_checked=len(imported['imported_raw_sha256']),png_visual_qa_confirmed=True,
        png_dimensions=images,raw_means_used_for_gain=True,fitted_values_used_for_gain=False,
        unsupported_extrapolation=False,observations_invented=False,source_sha256=digest(__file__),
        files={p.relative_to(public).as_posix():digest(p) for p in paths})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--public',required=True);p.add_argument('--visual-qa-confirmed',action='store_true');a=p.parse_args()
    r=validate(a.public,a.visual_qa_confirmed);(Path(a.public)/'EXPORT_VALIDATION.json').write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps({k:r[k] for k in ('status','questions','actual_measured_configurations','raw_import_files_checked')}))
