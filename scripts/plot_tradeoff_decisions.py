"""Explain observed cost/accuracy exchanges relative to a fixed Continue rule.

This is a post-hoc explanatory view of an already audited frozen study, not a
new endpoint or policy selection. Absolute points and the all-baseline mixture
frontier remain in the original figures. Marginal paired-question intervals
on the two axes are not a joint confidence region.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from scripts.audit_compare_study import audit_collection, digest, require
from scripts.plot_comparison import interval, save_figure
from voc_controller.tradeoff import _fixed, _replay

REFERENCE = 'CONTINUE_ELSE_STOP'
MODES = (
    ('VoC_GainCost_lambda_0.8', '#059669', 'low_cost'),
    ('VoC_GainCost_lambda_0', '#2563eb', 'accuracy_first'),
    ('VoC_GainCost_lambda_0.1', '#c2410c', 'prespecified'),
)


def contrast(accuracy, cost, reference_accuracy, reference_cost, indices):
    """Question means first; ratios of jointly resampled means, not mean ratios."""
    a, c, ra, rc = (np.asarray(v, float) for v in
                    (accuracy, cost, reference_accuracy, reference_cost))
    require(a.ndim == 1 and len(a)>0 and a.shape==c.shape==ra.shape==rc.shape,
            'Need matching nonempty question vectors')
    require(all(np.isfinite(v).all() for v in (a,c,ra,rc)) and (c>=0).all() and (rc>0).all(),
            'Need finite values and positive reference costs')
    savings = 100*(1-c.mean()/rc.mean())
    delta = 100*(a-ra).mean()
    return {'cost_saving_percent': float(savings), 'accuracy_change_pp': float(delta),
            'cost_saving_bootstrap_95': interval(100*(1-c[indices].mean(axis=1)/rc[indices].mean(axis=1))),
            'accuracy_change_bootstrap_95': interval(100*(a[indices]-ra[indices]).mean(axis=1))}


def analyze(comparison, analysis, samples=20000):
    require(type(samples) is int and samples>0, 'Use positive bootstrap samples')
    directory = Path(comparison)
    manifest, items, raw, proof = audit_collection(directory, 'compare')
    official = json.loads(Path(analysis).read_text())
    require(not official['fixture_preview'] and official['questions']==len(items), 'Wrong audited analysis')
    require(official['input_sha256']==proof['sha256'], 'Frozen source/analysis hash mismatch')
    outcomes={}
    for row in raw: outcomes.setdefault((row['state_id'],row['action']),[]).append(row)
    policies = _fixed(items,outcomes)
    for name in manifest['frozen_models']:
        policies[name]=_replay(items,outcomes,lambda item,n=name:(item['policies'][n]['action'],
            item['policies'][n]['controller_s'],item['policies'][n].get('overhead',{})))
    for rows in policies.values():
        for item,row in zip(items,rows): row['full_solver_s']+=item['eligibility_s']+row['controller_s_cpu']
        rows.sort(key=lambda row:row['question_key'])
    keys=[row['question_key'] for row in policies[REFERENCE]]
    require(len(set(keys))==len(keys) and all([r['question_key'] for r in v]==keys for v in policies.values()),
            'Need identical independent question groups')
    rng=random.Random(42);n=len(keys)
    indices=np.asarray([rng.choices(range(n),k=n) for _ in range(samples)])
    reference=policies[REFERENCE]
    ra=np.asarray([r['accuracy'] for r in reference]);rc=np.asarray([r['full_generated_tokens'] for r in reference])
    points=[]
    reported={p['name']:p for p in official['points']}
    for name,rows in policies.items():
        a=np.asarray([r['accuracy'] for r in rows]);c=np.asarray([r['full_generated_tokens'] for r in rows])
        require(np.isclose(a.mean(),reported[name]['accuracy'],rtol=0,atol=1e-12) and
                np.isclose(c.mean(),reported[name]['full_generated_tokens'],rtol=0,atol=1e-10),
                'Relative and audited absolute means disagree')
        point={'name':name,'accuracy':float(a.mean()),'generated_tokens':float(c.mean()),
               'actions':dict(Counter(r['action'] for r in rows)),
               'solo_seconds':float(np.mean([r['full_solver_s'] for r in rows])),
               'cost_saving_percent':float(100*(1-c.mean()/rc.mean())),
               'accuracy_change_pp':float(100*(a-ra).mean())}
        if name in {m[0] for m in MODES}:
            point.update(contrast(a,c,ra,rc,indices))
        points.append(point)
    return {'role':official['analysis_role'],'questions':n,'reference':REFERENCE,'points':points,
            'analysis_role':'post-hoc explanatory view; no replacement endpoint',
            'bootstrap':{'samples':samples,'seed':42,'unit':'paired question; repeats averaged first',
                         'intervals':'Marginal pointwise intervals, not a joint confidence region'},
            'input_sha256':proof['sha256'],'audited_analysis_sha256':digest(analysis),
            'source_sha256':digest(__file__),'note':__doc__}


def configure(language,font_path):
    family='DejaVu Sans'
    if language=='zh':
        require(font_path and Path(font_path).is_file(), 'Chinese view needs an installed CJK --font-path')
        font_manager.fontManager.addfont(font_path)
        family=font_manager.FontProperties(fname=font_path).get_name()
    plt.rcParams.update({'font.family':family,'font.size':12,'axes.unicode_minus':False,
        'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#cbd5e1',
        'text.color':'#0f172a','axes.labelcolor':'#334155','figure.facecolor':'white','savefig.facecolor':'white'})


def render(report, output, language='en',font_path=None):
    configure(language,font_path);zh=language=='zh'
    points={p['name']:p for p in report['points']};ref=points[REFERENCE]
    cheap=points[MODES[0][0]];loss=-cheap['accuracy_change_pp']
    fig=plt.figure(figsize=(12.8,8));ax=fig.add_axes([.085,.23,.56,.51])
    role={'primary':'主评测','supplementary':'补充评测','pooled-supplementary':'补充合并',
          'followup-pilot':'后续试跑'}[report['role']] if zh else report['role']
    title=(f"少用 {cheap['cost_saving_percent']:.1f}% tokens，准确率变化 {cheap['accuracy_change_pp']:+.2f} 个百分点"
           if zh else f"{cheap['cost_saving_percent']:.1f}% fewer tokens, {cheap['accuracy_change_pp']:+.2f} pp accuracy")
    fig.text(.065,.94,title,fontsize=22,fontweight='bold')
    fig.text(.065,.885,(f"{role} · {report['questions']} 题 · 相对固定 Continue · 实际均值与配对区间" if zh else
        f"{role} · {report['questions']} questions · relative to fixed Continue · paired intervals"),fontsize=12,color='#475569')
    fig.text(.065,.83,("横轴看省多少计算，纵轴看因此多答对或少答对多少题。" if zh else
        'Right means cheaper. Up means more accurate. The trade-off is explicit.'),fontsize=13)
    selected=[points[name] for name,_,_ in MODES]
    xs=[p['cost_saving_percent'] for p in selected];ys=[p['accuracy_change_pp'] for p in selected]
    xmin=min(-10.,min(p['cost_saving_bootstrap_95']['low'] for p in selected)-3.,
             min(p['cost_saving_percent'] for p in report['points'])-3.)
    xmax=max(10.,max(p['cost_saving_bootstrap_95']['high'] for p in selected)+3.,
             max(p['cost_saving_percent'] for p in report['points'])+3.)
    ymin=min(-2.,min(p['accuracy_change_bootstrap_95']['low'] for p in selected)-1.5)
    ymax=max(2.,max(p['accuracy_change_bootstrap_95']['high'] for p in selected)+1.5)
    ax.set(xlim=(xmin,xmax),ylim=(ymin,ymax))
    ax.axhspan(0,ymax,xmin=(0-xmin)/(xmax-xmin),color='#ecfdf5',zorder=0)
    ax.axhspan(ymin,0,xmax=(0-xmin)/(xmax-xmin),color='#fff7ed',zorder=0)
    ax.axhline(0,color='#64748b',lw=1.3);ax.axvline(0,color='#64748b',lw=1.3)
    ax.grid(alpha=.3,color='#cbd5e1');ax.set_axisbelow(True)
    for p in report['points']:
        ax.scatter(p['cost_saving_percent'],p['accuracy_change_pp'],s=25,color='#94a3b8',alpha=.4,zorder=2)
    ax.scatter(0,0,marker='D',s=65,color='#0f172a',zorder=6)
    ax.annotate('Continue',(0,0),xytext=(7,10),textcoords='offset points',fontsize=10,fontweight='bold')
    labels={'low_cost':'省成本 λ=0.8' if zh else 'Low cost λ=0.8',
            'accuracy_first':'准确率优先 λ=0' if zh else 'Accuracy first λ=0',
            'prespecified':'预设主点 λ=0.1' if zh else 'Prespecified λ=0.1'}
    if cheap.get('actions')=={'STOP':report['questions']}:
        labels['low_cost']+=' / Stop'
    offsets={'low_cost':(-10,-32),'accuracy_first':(-8,30),'prespecified':(-8,-35)}
    for name,color,key in MODES:
        p=points[name];x=p['cost_saving_percent'];y=p['accuracy_change_pp']
        xb=p['cost_saving_bootstrap_95'];yb=p['accuracy_change_bootstrap_95']
        # Draw interval midpoints separately: percentile bounds need not contain estimates.
        ax.errorbar((xb['low']+xb['high'])/2,y,xerr=(xb['high']-xb['low'])/2,fmt='none',color=color,alpha=.65,lw=1.2,capsize=3)
        ax.errorbar(x,(yb['low']+yb['high'])/2,yerr=(yb['high']-yb['low'])/2,fmt='none',color=color,alpha=.65,lw=1.2,capsize=3)
        ax.scatter(x,y,s=100,color=color,edgecolor='white',linewidth=1,zorder=7)
        ax.annotate(labels[key],(x,y),xytext=offsets[key],textcoords='offset points',ha='right',fontsize=10,color=color,
                    arrowprops={'arrowstyle':'-','color':color,'lw':.7})
    ax.annotate('',(cheap['cost_saving_percent'],cheap['accuracy_change_pp']),(0,0),
                arrowprops={'arrowstyle':'->','lw':2.3,'color':'#059669','alpha':.8})
    ax.text(.97,.97,'更省且更准' if zh else 'Cheaper + more accurate',ha='right',va='top',transform=ax.transAxes,color='#047857',fontsize=10)
    ax.text(.03,.03,'更贵且更不准' if zh else 'Costlier + less accurate',ha='left',transform=ax.transAxes,color='#9a3412',fontsize=10)
    ax.set_xlabel('推理 tokens 节省（%；越右越省）' if zh else 'Generated-token saving (%; right is cheaper)',labelpad=10)
    ax.set_ylabel('准确率变化（百分点；越上越准）' if zh else 'Accuracy change (pp; up is better)',labelpad=10)
    for index,(name,color,key) in enumerate(MODES):
        p=points[name];y=.715-index*.185
        fig.text(.705,y,labels[key],fontsize=13,color=color,fontweight='bold')
        fig.text(.705,y-.047,f"{p['generated_tokens']:.0f} tokens  /  {p['accuracy']:.1%}",fontsize=17,fontweight='bold')
        fig.text(.705,y-.085,(f"每题 {p['solo_seconds']:.2f} 秒" if zh else f"{p['solo_seconds']:.2f} seconds/query"),fontsize=11,color='#475569')
        fig.text(.705,y-.12,(f"节省 {p['cost_saving_percent']:+.1f}% · 准确率 {p['accuracy_change_pp']:+.2f} pp" if zh else
                 f"Saving {p['cost_saving_percent']:+.1f}% · accuracy {p['accuracy_change_pp']:+.2f} pp"),fontsize=10,color=color)
    fig.text(.065,.125,(f"Continue 参照：{ref['generated_tokens']:.2f} tokens/题，{ref['accuracy']:.2%}，{ref['solo_seconds']:.2f} 秒/题。" if zh else
        f"Continue: {ref['generated_tokens']:.2f} tokens/query, {ref['accuracy']:.2%}, {ref['solo_seconds']:.2f} seconds/query."),fontsize=11)
    fig.text(.065,.077,('事后解释图，未改变主要终点；低成本点若全选 Stop 则明确标注。灰点保留其他冻结策略；未证明优胜。' if zh else
        'Post-hoc explanatory view; endpoints/data unchanged. This is not proof of superiority over all baselines.'),fontsize=9,color='#64748b')
    fig.text(.065,.04,('误差条：20,000次题目bootstrap的边际95%区间，非联合置信区域。完整前沿与不确定性另见原图。' if zh else
        'Bars: marginal 95% paired-question bootstrap; not a joint region. Full frontier/uncertainty remain in the original figures.'),fontsize=9,color='#64748b')
    save_figure(fig,Path(output)/f'tradeoff-decisions-{language}');plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison',required=True);parser.add_argument('--analysis',required=True)
    parser.add_argument('--output',required=True);parser.add_argument('--language',choices=('en','zh'),default='en')
    parser.add_argument('--font-path');args=parser.parse_args()
    destination=Path(args.output);destination.mkdir(parents=True,exist_ok=False)
    report=analyze(args.comparison,args.analysis)
    (destination/'decision-tradeoff.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    render(report,destination,args.language,args.font_path)
    print(json.dumps({'questions':report['questions'],'view':'cost saved versus accuracy change','output':str(destination)}))


if __name__=='__main__':main()
