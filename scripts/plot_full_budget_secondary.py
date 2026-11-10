"""Separate secondary comparison; retain every frozen full-cap operating point."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from scripts.analyze_budget_trial import SECONDARY,mixture_accuracy
from scripts.audit_compare_study import digest,require
from scripts.budget_gain import BUDGETS,PRICES
from scripts.plot_budget_trial import BLUE,INK,MUTED,TEAL,GOLD,ROSE,configure,headers,save,style

SERIES=[('Fixed',INK,'s','Fixed budgets / mixtures','--'),
        ('BudgetVoC',MUTED,'o','Original VoC','--'),
        ('FullBudgetBlind',ROSE,'D','Matched budget-blind','--'),
        ('FullBudgetConfidence',GOLD,'^','Matched confidence','-'),
        ('FullBudgetVoC',BLUE,'o','Full-budget selection VoC','-')]


def selected(points,group):
    if group=='Fixed':names=[f'Fixed_{b}' for b in BUDGETS]
    elif group=='FullBudgetConfidence':names=[f'{group}_cap_{b}' for b in BUDGETS]
    else:names=[f'{group}_cap_1536_lambda_{p:g}' for p in PRICES]
    require(all(n in points for n in names),'Missing frozen secondary comparison policies')
    return [points[n] for n in names]


def render(report,output):
    require(report['primary_endpoint'] is False and 'supplementary' in report['role'] and
            report['policy_count']==108 and report['secondary_choice_seals'] and
            report['synthetic_or_smoothed_points'] is False and report['test_selected_operating_point'] is False,
            'Require a complete audited secondary108-policy report')
    points={p['name']:p for p in report['points']}
    fig,axes=plt.subplots(1,2,figsize=(12.8,6.7))
    fig.subplots_adjust(left=.065,right=.97,bottom=.24,top=.76,wspace=.30)
    headers(fig,'Does full-budget validation improve the trade-off?',report)
    handles=[]
    for group,color,marker,label,linestyle in SERIES:
        rows=selected(points,group);cost=np.array([p['full_generated_tokens'] for p in rows])
        accuracy=np.array([p['accuracy'] for p in rows]);loss=np.array([p['total_loss'] for p in rows])
        for ax,values in zip(axes,(100*accuracy,100*loss)):
            ax.plot(cost,values,color=color,marker=marker,ms=6,ls='none' if group=='Fixed' else linestyle,
                    lw=1.8 if group=='FullBudgetVoC' else 1.,
                    markerfacecolor=color if group in ('Fixed','FullBudgetVoC') else 'white',
                    zorder=5 if group=='FullBudgetVoC' else 3)
        if group=='Fixed':
            grid=np.linspace(cost.min(),max(p['full_generated_tokens'] for p in points.values()),300)
            acc=mixture_accuracy(np.broadcast_to(cost,(len(grid),4)),
                                np.broadcast_to(accuracy,(len(grid),4)),grid)
            for ax,values in zip(axes,(100*acc,100*(1-acc+.1*grid/1024))):
                ax.plot(grid,values,color=color,lw=1.,ls='--',zorder=1)
        handles.append(Line2D([],[],color=color,marker=marker,lw=1.2,ls=linestyle,
            markerfacecolor=color if group in ('Fixed','FullBudgetVoC') else 'white',label=label))
    primary=points[SECONDARY]
    for ax,key,factor in zip(axes,('accuracy','total_loss'),(100,100)):
        x=primary['full_generated_tokens'];y=factor*primary[key]
        ax.plot(primary['full_generated_tokens_bootstrap_95'],[y,y],color=BLUE,alpha=.5,lw=1.5,zorder=2)
        ax.plot([x,x],factor*np.array(primary[key+'_bootstrap_95']),color=BLUE,alpha=.5,lw=1.5,zorder=2)
        ax.scatter([x],[y],s=110,facecolors='none',edgecolors=TEAL,lw=1.5,zorder=6)
        ax.annotate('New VoC λ = 0.1',(x,y),xytext=(8,12),textcoords='offset points',fontsize=8,color=BLUE)
        ax.set_xlabel('Full generated tokens / problem');style(ax)
    axes[0].set_title('A  Accuracy at measured inference cost',pad=15);axes[0].set_ylabel('Answer accuracy (%)')
    axes[1].set_title('B  One fixed price for every policy',pad=15);axes[1].set_ylabel('Total loss × 100  ↓')
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.095),ncol=3,frameon=False,columnspacing=2)
    fig.text(.065,.045,'Secondary offline replay, frozen before B/C outcomes. All six full-cap prices shown; matched confidence uses four hard caps.',
             fontsize=8,color=MUTED)
    fig.text(.065,.018,'Loss = (1 − accuracy) + 0.1 × full tokens / 1024. Whiskers: paired 95% intervals for new VoC λ = 0.1; no fitted curves.',
             fontsize=8,color=MUTED)
    save(fig,output/'full-budget-secondary')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('analysis','output'):parser.add_argument('--'+name,required=True)
    args=parser.parse_args();report=json.loads(Path(args.analysis).read_text())
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False);configure();render(report,output)
    (output/'figure-provenance.json').write_text(json.dumps({'analysis_sha256':digest(args.analysis),
        'source_sha256':digest(__file__),'role':report['role'],'secondary_choice_seals':report['secondary_choice_seals'],
        'all108_policies_retained_in_source_analysis':True,'synthetic_or_smoothed_points':False,
        'connections':'Discrete frozen policy reading guides, not a fit or new observations',
        'figures':{p.name:digest(p) for p in sorted(output.glob('*'))}},indent=2)+'\n')


if __name__=='__main__':main()
