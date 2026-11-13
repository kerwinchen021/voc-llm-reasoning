"""Expose every grid-vs-Fixed512 contrast, with explicit post-selection scope."""
from pathlib import Path
import argparse,csv,json
import numpy as np
from scripts.audit_compare_study import digest,require
from scripts.analyze_joint_v2 import direct_contrast
from voc_controller.pipeline import read_jsonl


def analyze(analysis,root,output):
    analysis,root,output=Path(analysis),Path(root),Path(output);a=json.loads(analysis.read_text());matrix=np.load(analysis.parent/'block-means.npy',allow_pickle=False)
    require(a['status']=='complete' and matrix.shape==(a['blocks'],len(a['points']),4),'Require completed raw-mean analysis')
    points=a['points'];ids=[p['configuration_id'] for p in points];observed=matrix.mean(0);rng=np.random.default_rng(20261113)
    draws=matrix[rng.integers(a['blocks'],size=(a['bootstrap_draws'],a['blocks']))].mean(1)
    reference=a['primary_direct_contrast']['baseline'];b=ids.index(reference);baseline={q['problem_id']:q for batch in read_jsonl(root/'test'/reference.split('::')[-1]/'batches.jsonl') for q in batch['queries']}
    candidates=a['groups']['Token VoC']+a['groups']['Joint VoC'];rows=[]
    for name in candidates:
        i=ids.index(name);r=direct_contrast(ids,observed,draws,i,b)
        qs={q['problem_id']:q for batch in read_jsonl(root/'test'/name.split('::')[-1]/'batches.jsonl') for q in batch['queries']}
        require(qs.keys()==baseline.keys(),'Lost shared questions')
        fixes=sum(q['correct'] and not baseline[k]['correct'] for k,q in qs.items());harms=sum(not q['correct'] and baseline[k]['correct'] for k,q in qs.items())
        require(abs(100*(fixes-harms)/a['questions']-r['accuracy_difference_pp'])<1e-8,'Question pairing differs')
        r.update(candidate_correct=sum(q['correct'] for q in qs.values()),baseline_correct=sum(q['correct'] for q in baseline.values()),
            questions=a['questions'],question_paired_corrections=fixes,question_paired_harms=harms,
            registered_primary=name==a['primary_direct_contrast']['candidate'],post_selection_scope=name!=a['primary_direct_contrast']['candidate'])
        rows.append(r)
    report=dict(status='complete',contrasts=rows,source_analysis_sha256=digest(analysis),source_sha256=digest(__file__),
        scope='All measured candidate grid points are retained. Except the registered primary, these contrasts are exploratory, selected after seeing the test bank. Percentile intervals are unadjusted for this grid selection and do not prove population accuracy equivalence. Question-paired whole policies regenerate checkpoints; no mismatches or wrong answers are dropped.')
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    with output.with_suffix('.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows({k:json.dumps(v) if isinstance(v,dict) else v for k,v in r.items()} for r in rows)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('analysis','root','output'):p.add_argument('--'+k,required=True)
    a=p.parse_args();r=analyze(a.analysis,a.root,a.output);print(json.dumps(dict(contrasts=len(r['contrasts']),status=r['status'])))
