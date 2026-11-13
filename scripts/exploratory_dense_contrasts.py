"""Expose every grid-vs-Fixed512 contrast, with explicit post-selection scope."""
from pathlib import Path
import argparse,csv,json
import numpy as np
from scripts.audit_compare_study import digest,require
from scripts.analyze_joint_v2 import direct_contrast
from voc_controller.pipeline import read_jsonl


def analyze(analysis,root,output,registry=None):
    analysis,root,output=Path(analysis),Path(root),Path(output);a=json.loads(analysis.read_text());matrix=np.load(analysis.parent/'block-means.npy',allow_pickle=False)
    require(a['status']=='complete' and matrix.shape==(a['blocks'],len(a['points']),4),'Require completed raw-mean analysis')
    points=a['points'];ids=[p['configuration_id'] for p in points];observed=matrix.mean(0);rng=np.random.default_rng(20261113)
    draws=matrix[rng.integers(a['blocks'],size=(a['bootstrap_draws'],a['blocks']))].mean(1)
    reference=a['primary_direct_contrast']['baseline'];b=ids.index(reference);baseline={q['problem_id']:q for batch in read_jsonl(root/'test'/reference.split('::')[-1]/'batches.jsonl') for q in batch['queries']}
    candidates=a['groups']['Token VoC']+a['groups']['Joint VoC'];rows=[]
    if registry is not None:
        reg=json.loads(Path(registry).read_text())
        require(reg['status']=='prospective_frozen_confirmation'
            and reg['primary_configuration']==a['primary_direct_contrast']['candidate']
            and set(candidates)=={c['configuration_id'] for c in reg['configurations'] if c['family']=='dense_stop'}
            and set(ids)=={c['configuration_id'] for c in reg['configurations']},
            'Prespecified-secondary status requires the exact frozen registry')
    for name in candidates:
        i=ids.index(name);r=direct_contrast(ids,observed,draws,i,b)
        qs={q['problem_id']:q for batch in read_jsonl(root/'test'/name.split('::')[-1]/'batches.jsonl') for q in batch['queries']}
        require(qs.keys()==baseline.keys(),'Lost shared questions')
        fixes=sum(q['correct'] and not baseline[k]['correct'] for k,q in qs.items());harms=sum(not q['correct'] and baseline[k]['correct'] for k,q in qs.items())
        require(abs(100*(fixes-harms)/a['questions']-r['accuracy_difference_pp'])<1e-8,'Question pairing differs')
        r.update(candidate_correct=sum(q['correct'] for q in qs.values()),baseline_correct=sum(q['correct'] for q in baseline.values()),
            questions=a['questions'],question_paired_corrections=fixes,question_paired_harms=harms,
            registered_primary=name==a['primary_direct_contrast']['candidate'],
            prespecified_secondary=registry is not None and name!=a['primary_direct_contrast']['candidate'],
            post_selection_scope=registry is None and name!=a['primary_direct_contrast']['candidate'])
        rows.append(r)
    scope=('All four candidates and their three fixed secondary comparisons were specified in the frozen registry before target unblinding. The one registered primary remains primary; secondary percentile intervals are unadjusted for multiplicity and do not establish population equivalence. '
        if registry is not None else 'All measured candidate grid points are retained. Contrasts highlighted outside the registered primary remain exploratory; intervals are unadjusted for selecting grid points and do not establish population equivalence. ')
    report=dict(status='complete',contrasts=rows,source_analysis_sha256=digest(analysis),source_sha256=digest(__file__),
        prespecified_secondary_registry_sha256=None if registry is None else digest(registry),
        scope=scope+'Question-paired whole policies regenerate checkpoints; no mismatches or wrong answers are dropped.')
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    with output.with_suffix('.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows({k:json.dumps(v) if isinstance(v,dict) else v for k,v in r.items()} for r in rows)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('analysis','root','output'):p.add_argument('--'+k,required=True)
    p.add_argument('--registry');a=p.parse_args();r=analyze(a.analysis,a.root,a.output,a.registry);print(json.dumps(dict(contrasts=len(r['contrasts']),status=r['status'])))
