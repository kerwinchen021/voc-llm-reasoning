"""Two controlled comparisons: equal accuracy and equal inference resources."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from scripts.audit_compare_study import digest,require
from scripts.plot_budget_trial import configure,save,style,INK,MUTED,BLUE,TEAL,GOLD,ROSE

STYLE={
    'Fixed budgets':(INK,'s','Fixed budgets'),
    'Confidence stopping':(GOLD,'^','Confidence stopping'),
    'Budget-blind':(ROSE,'D','Budget-blind'),
    'Accuracy-only / original heads':('#7850a8','P','Accuracy-only, same heads'),
    'Original cost-aware VoC':('#6988a8','o','Original cost-aware VoC'),
    'Matched confidence':('#b49858','^','Matched confidence'),
    'Matched budget-blind':('#ad829c','D','Matched budget-blind'),
    'Accuracy-only / full-budget heads':('#7850a8','P','Accuracy-only, new heads'),
    'Full-budget cost-aware VoC':(BLUE,'*','Full-budget cost-aware VoC'),
    'All measured baselines':(INK,None,'Best of measured baselines'),
}
LABELS={'full_generated_tokens':'Full generated tokens / question',
        'full_solo_seconds':'Solo response time / question (seconds)'}


def visible_groups(report):
    wanted=['Fixed budgets','Confidence stopping','Budget-blind','Accuracy-only / original heads']
    if report['candidate_family'].startswith('Full-budget'):
        wanted=['Fixed budgets','Original cost-aware VoC','Matched confidence','Matched budget-blind',
                'Accuracy-only / full-budget heads']
    return [g for g in [*wanted,'All measured baselines',report['candidate_family']] if g in report['groups']]


def heading(fig,title,report):
    fig.text(.065,.975,'VALUE OF COMPUTATION / CONTROLLED COMPARISONS',va='top',fontsize=8,color=BLUE,weight='bold')
    fig.text(.065,.925,title,va='top',fontsize=23,weight='bold')
    scope='supplementary' if 'supplementary' in report['parent_analysis_role'] else 'primary cohort'
    fig.text(.065,.86,f"Frozen Qwen3-0.6B · {report['questions']} held-out questions · {scope} · paired repeated outcomes",fontsize=10,color=MUTED)


def whisker(ax,x,bounds,color=BLUE):
    if bounds is not None:ax.plot([x,x],bounds,color=color,lw=1.5,zorder=3)


def draw_curves(ax,report,metric,inverse=False):
    points={p['name']:p for p in report['points']};groups=visible_groups(report)
    for group in groups:
        color,marker,label=STYLE[group];candidate=group==report['candidate_family'];best=group=='All measured baselines'
        if candidate:color=BLUE
        curve=next(c for c in report['curves'] if c['metric']==metric and c['group']==group)
        rows=curve['same_quality' if inverse else 'same_resource']
        x=[100*r['target_accuracy'] if inverse else r['resource_cap'] for r in rows]
        y=[r['minimum_mean_cost'] if inverse else (None if r['accuracy'] is None else 100*r['accuracy']) for r in rows]
        ax.plot(x,[np.nan if v is None else v for v in y],color=color,
            lw=2.4 if candidate else (1.8 if best else 1.),ls='-' if candidate else '--',
            alpha=1. if candidate or best else .65,zorder=5 if candidate else 2,label=label)
        if marker:
            observations=[points[n] for n in report['groups'][group]]
            ax.scatter([100*p['accuracy'] if inverse else p[metric] for p in observations],
                [p[metric] if inverse else 100*p['accuracy'] for p in observations],
                marker=marker,s=70 if candidate else 30,facecolors=color if candidate else 'white',
                edgecolors=color,linewidths=.9,alpha=1. if candidate else .65,zorder=6 if candidate else 3)
    if inverse:
        for target in (.6,.7,.8):ax.axvline(100*target,color='#e2e7ee',lw=.7,zorder=0)
        lo=max(0.,min(p['accuracy'] for p in points.values())*100-3.)
        hi=min(100.,max(p['accuracy'] for p in points.values())*100+3.)
        ax.set_xlim(lo,hi);ax.set_xlabel('Required answer accuracy (%)');ax.set_ylabel(LABELS[metric])
    else:ax.set_xlabel(LABELS[metric]+' budget');ax.set_ylabel('Best attainable accuracy (%)')
    style(ax)


def render(report,output):
    require(report['raw_files_rewritten'] is False and report['bootstrap'] and report['questions']>1,
            'Need paired audited-study comparisons')
    configure();output=Path(output);output.mkdir(parents=True,exist_ok=False)
    for inverse,stem,title in [(True,'equal-accuracy','At the same accuracy, how much compute is saved?'),
                               (False,'equal-resources','At the same budget, how much more accurate?')]:
        fig,axes=plt.subplots(2,2,figsize=(14.3,10.4),gridspec_kw={'height_ratios':[1.4,1]})
        fig.subplots_adjust(left=.065,right=.97,bottom=.19,top=.77,wspace=.28,hspace=.54)
        heading(fig,title,report)
        for column,metric in enumerate(LABELS):
            ax=axes[0,column];draw_curves(ax,report,metric,inverse)
            ax.set_title(('A  ' if column==0 else 'B  ')+('Tokens' if column==0 else 'Measured response time'),pad=14)
            lower=axes[1,column];lower.axhline(0,color='#9caabc',lw=.9)
            if inverse:
                rows=[r for r in report['same_quality'] if r['metric']==metric]
                for i,row in enumerate(rows):
                    value=row['saving_percent']
                    if value is None:lower.text(i,0,'N/A',ha='center',va='bottom',fontsize=9,color=MUTED);continue
                    lower.scatter(i,value,s=46,color=BLUE,zorder=4)
                    bounds=row.get('saving_uncertainty',{}).get('bootstrap_95');whisker(lower,i,bounds)
                    lower.annotate(f'{value:+.2f}%',(i,value),xytext=(0,8),textcoords='offset points',ha='center',fontsize=9)
                    if bounds is None:lower.annotate('CI N/A',(i,value),xytext=(0,-15),textcoords='offset points',ha='center',fontsize=7,color=MUTED)
                lower.set_xticks(range(len(rows)),[f"{r['target_accuracy']:.0%}" for r in rows])
                lower.set_xlabel('Required answer accuracy');lower.set_ylabel('Cost saving versus best baseline (%)')
                lower.set_title('C  Equal-quality token savings' if column==0 else 'D  Equal-quality time savings',pad=14)
            else:
                groups=visible_groups(report)
                rows=[next(r for r in report['same_resource'] if r['metric']==metric and r['baseline_group']==g)
                      for g in groups if g!=report['candidate_family']]
                for i,row in enumerate(rows):
                    value=row['accuracy_advantage_pp']
                    if value is None:lower.text(i,0,'N/A',ha='center',va='bottom',fontsize=8,color=MUTED);continue
                    lower.scatter(i,value,s=45,color=BLUE,zorder=4)
                    bounds=row.get('uncertainty',{}).get('bootstrap_95');whisker(lower,i,bounds)
                    if bounds is None:lower.annotate('CI N/A',(i,value),xytext=(0,-15),textcoords='offset points',ha='center',fontsize=7,color=MUTED)
                labels=[STYLE[r['baseline_group']][2].replace(' ','\n',1) for r in rows]
                lower.set_xticks(range(len(rows)),labels,fontsize=7.5)
                lower.set_ylabel('Accuracy advantage (percentage points)')
                lower.set_title('C  Registered λ = 0.1 at equal tokens' if column==0 else 'D  Registered λ = 0.1 at equal time',pad=14)
            style(lower);lower.margins(x=.18,y=.3)
            lower.set_xlim(-.5,len(rows)-.5)
            low,high=lower.get_ylim();lower.set_ylim(min(low,-1.),max(high,1.))
        handles=[Line2D([],[],color=BLUE if g==report['candidate_family'] else STYLE[g][0],marker=STYLE[g][1],lw=2 if g==report['candidate_family'] else 1,
            ls='-' if g==report['candidate_family'] else '--',label=STYLE[g][2]) for g in visible_groups(report)]
        fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.079),ncol=3,frameon=False,fontsize=9,columnspacing=2.)
        fig.text(.065,.042,'Markers are actual frozen policies. Curves are sample-estimated expected mixtures; they do not represent new evaluated controllers.',fontsize=8,color=MUTED)
        fig.text(.065,.021,'Bottom panels: paired pointwise 95% intervals; CI N/A retains infeasible draws. No extrapolation or published-method reproduction claim.',fontsize=8,color=MUTED)
        save(fig,output/stem)
    (output/'figure-provenance.json').write_text(json.dumps({'source_sha256':digest(__file__),
        'comparison_role':report['role'],'parent_analysis_sha256':report['parent_analysis_sha256'],
        'synthetic_measurements':False,'model_superiority_assumed':False,
        'figures':{p.name:digest(p) for p in sorted(output.glob('*'))}},indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--comparison',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();render(json.loads(Path(args.comparison).read_text()),args.output)


if __name__=='__main__':main()
