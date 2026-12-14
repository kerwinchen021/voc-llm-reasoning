"""Restrained vector figures from audited, frozen, actual budget interventions."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from scripts.audit_compare_study import digest,require
from scripts.analyze_budget_trial import mixture_accuracy
from scripts.budget_gain import BUDGETS,PRICES

INK='#152238';MUTED='#66758c';BLUE='#315efb';TEAL='#009c86';GOLD='#bd8b35';ROSE='#b76b88'
STYLES={'Fixed':(INK,'s','Fixed budget'), 'BudgetVoC':(BLUE,'o','Budget-aware VoC'),
        'Confidence':(GOLD,'^','Confidence stopping'), 'BudgetBlind':(ROSE,'D','Budget-blind ablation')}


def configure():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,
        'axes.labelsize':10,'axes.titleweight':'bold','axes.titlelocation':'left',
        'text.color':INK,'axes.labelcolor':INK,'axes.edgecolor':'#d8dfe8',
        'xtick.color':MUTED,'ytick.color':MUTED,'axes.spines.top':False,'axes.spines.right':False,
        'axes.linewidth':.8,'figure.facecolor':'white','savefig.facecolor':'white',
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})


def save(fig,stem):
    for ext in ('png','pdf','svg'):
        path=Path(str(stem)+'.'+ext);fig.savefig(path,dpi=300,bbox_inches='tight')
        if ext=='svg':path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
    plt.close(fig)


def style(ax):
    ax.grid(axis='y',color='#e9edf3',linewidth=.7);ax.set_axisbelow(True)
    ax.tick_params(length=3,pad=5);ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.margins(x=.13,y=.18)


def headers(fig,title,report):
    masthead='VALUE OF COMPUTATION / HELD-OUT EVALUATION'
    if 'supplementary' in report['role']:masthead+=' / SUPPLEMENTARY'
    elif report['questions']<=20:masthead+=' / PILOT'
    fig.text(.065,.975,masthead,fontsize=8,color=BLUE,weight='bold',va='top')
    fig.text(.065,.928,title,fontsize=20,weight='bold',va='top')
    fig.text(.065,.866,f"Frozen Qwen3-0.6B  ·  GSM8K, n = {report['questions']}  ·  2 paired rollouts per budget",
             fontsize=10,color=MUTED,va='top')


def point_series(points,group):
    if group in ('BudgetVoC','BudgetBlind'):
        return [points[f'{group}_cap_1536_lambda_{p:g}'] for p in PRICES]
    if group=='Fixed':return [points[f'Fixed_{b}'] for b in BUDGETS]
    return [points[f'Confidence_cap_{b}'] for b in BUDGETS]


def groups(points):
    return ['Fixed','Confidence',*(['BudgetBlind'] if 'BudgetBlind_cap_1536_lambda_0.1' in points else []),'BudgetVoC']


def annotate_prices(ax,series,xkey,ykey,yscale=1):
    # Collisions remain at their actual coordinates; consolidate labels, never jitter data.
    labels=defaultdict(list);coordinates={}
    for price,row in zip(PRICES,series):
        if price in (0.,.1,.8):
            key=(round(row[xkey],2 if xkey=='full_solo_seconds' else 8),round(yscale*row[ykey],8))
            labels[key].append(f'{price:g}');coordinates.setdefault(key,(row[xkey],yscale*row[ykey]))
    for index,(key,values) in enumerate(labels.items()):
        x,y=coordinates[key]
        text='λ = '+', '.join(values)
        ax.annotate(text,(x,y),xytext=(7,10 if index%2==0 else -17),textcoords='offset points',
                    color=BLUE,fontsize=8,annotation_clip=True)


def absolute(ax,points,xkey,xlabel,uncertainty=False):
    for group in groups(points):
        color,marker,label=STYLES[group];series=point_series(points,group)
        if group=='Fixed':
            cost=np.asarray([p[xkey] for p in series]);accuracy=np.asarray([p['accuracy'] for p in series])
            maximum=max(p[xkey] for p in points.values())
            grid=np.linspace(cost.min(),max(cost.max(),maximum),300)
            envelope=mixture_accuracy(np.broadcast_to(cost,(len(grid),4)),
                                      np.broadcast_to(accuracy,(len(grid),4)),grid)
            ax.plot(grid,100*envelope,color=color,lw=1.1,ls='--',zorder=1)
            ax.plot(cost,100*accuracy,color=color,marker=marker,ms=6,ls='none',
                    label='Fixed budgets / mixtures',zorder=2)
            continue
        ax.plot([p[xkey] for p in series],[100*p['accuracy'] for p in series],
                color=color,marker=marker,lw=1.65 if group=='BudgetVoC' else 1.1,ms=6,
                markerfacecolor='white' if group=='BudgetBlind' else color,
                linestyle='--' if group in ('Fixed','BudgetBlind') else '-',label=label,zorder=4 if group=='BudgetVoC' else 2)
    if uncertainty:
        p=points['BudgetVoC_cap_1536_lambda_0.1'];x=p[xkey+'_bootstrap_95'];y=p['accuracy_bootstrap_95']
        # Plot interval bounds directly; percentile CIs need not contain the point estimate.
        ax.plot(x,[100*p['accuracy']]*2,color=BLUE,alpha=.4,lw=2,zorder=1)
        ax.plot([p[xkey]]*2,100*np.array(y),color=BLUE,alpha=.4,lw=2,zorder=1)
    annotate_prices(ax,point_series(points,'BudgetVoC'),xkey,'accuracy',100)
    for b,offset in ((0,(-5,-17)),(1536,(-8,-25))):
        p=points[f'Fixed_{b}'];ax.annotate(f'Fixed {b}',(p[xkey],100*p['accuracy']),
            xytext=offset,textcoords='offset points',fontsize=8,color=INK,
            ha='right')
    ax.set(xlabel=xlabel,ylabel='Answer accuracy (%)');style(ax)


def render_main(report,output):
    points={p['name']:p for p in report['points']};fig,axes=plt.subplots(1,2,figsize=(12.2,6.3))
    fig.subplots_adjust(left=.065,right=.97,bottom=.20,top=.76,wspace=.31)
    headers(fig,'Measured reasoning trade-offs',report)
    ax=axes[0];absolute(ax,points,'full_generated_tokens','Full generated tokens / problem')
    ax.set_title('A  Accuracy versus actual compute',pad=15)
    ax=axes[1];ax.axhline(0,color='#b5bfce',lw=.9);ax.axvline(0,color='#b5bfce',lw=.9)
    series=point_series(points,'BudgetVoC')
    for p,price in zip(series,PRICES):
        x=p['cost_saving_percent_vs_fixed1536'];y=p['accuracy_change_pp_vs_fixed1536']
        primary=price==.1;size=75 if primary else 35
        if price in (0.,.1,.8):
            ax.plot(p['cost_saving_percent_bootstrap_95'],[y,y],color=BLUE,alpha=.3,lw=1.1,zorder=1)
            ax.plot([x,x],p['accuracy_change_pp_bootstrap_95'],color=BLUE,alpha=.3,lw=1.1,zorder=1)
        ax.scatter(x,y,s=size,color=BLUE,edgecolors='white',linewidth=.7,zorder=4)
    ax.plot([p['cost_saving_percent_vs_fixed1536'] for p in series],
            [p['accuracy_change_pp_vs_fixed1536'] for p in series],color=BLUE,lw=1.3,zorder=3)
    annotate_prices(ax,series,'cost_saving_percent_vs_fixed1536','accuracy_change_pp_vs_fixed1536')
    ax.scatter([0],[0],marker='s',s=35,color=INK,zorder=5)
    ax.set_title('B  What does saving compute cost?',pad=15)
    ax.set(xlabel='Token saving versus Fixed 1536 (%)',ylabel='Accuracy change versus Fixed 1536 (pp)');style(ax)
    fig.legend(handles=[Line2D([],[],color=STYLES[g][0],marker=STYLES[g][1],lw=1.2,
               markerfacecolor='white' if g=='BudgetBlind' else STYLES[g][0],
               linestyle='--' if g in ('Fixed','BudgetBlind') else '-',
               label='Fixed budgets / mixtures' if g=='Fixed' else STYLES[g][2]) for g in groups(points)],
               loc='lower center',bbox_to_anchor=(.5,.075),ncol=len(groups(points)),frameon=False,columnspacing=2)
    fig.text(.065,.025,'Dots: measured policies. Dashed reference: fixed-rule mixtures. Whiskers in B: paired 95% intervals at λ = 0, 0.1, 0.8.',
             color=MUTED,fontsize=8)
    save(fig,output/'tradeoff')


def render_budget_response(report,output):
    points={p['name']:p for p in report['points']};fig,axes=plt.subplots(1,2,figsize=(12.2,6.3))
    fig.subplots_adjust(left=.065,right=.97,bottom=.20,top=.76,wspace=.32)
    headers(fig,'Four independently executed reasoning budgets',report)
    for group in groups(points):
        color,marker,label=STYLES[group]
        names=[f'Fixed_{b}' if group=='Fixed' else f'Confidence_cap_{b}' if group=='Confidence'
               else f'{group}_cap_{b}_lambda_0.1' for b in BUDGETS]
        series=[points[n] for n in names]
        for ax,metric,factor in [(axes[0],'accuracy',100),(axes[1],'total_loss',100)]:
            ax.plot(BUDGETS,[factor*p[metric] for p in series],marker=marker,color=color,ms=6,lw=1.6 if group=='BudgetVoC' else 1.1,
                    markerfacecolor='white' if group=='BudgetBlind' else color,label=label,
                    linestyle='--' if group in ('Fixed','BudgetBlind') else '-')
    for ax in axes:ax.set_xticks(BUDGETS);ax.set_xlabel('Maximum extra reasoning allowance (tokens)');style(ax)
    axes[0].set_title('A  Accuracy under each hard cap',pad=15);axes[0].set_ylabel('Answer accuracy (%)')
    axes[1].set_title('B  Errors and compute, one fixed price',pad=15);axes[1].set_ylabel('Total loss × 100  ↓')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.075),
               ncol=len(groups(points)),frameon=False,columnspacing=2)
    fig.text(.065,.025,'All VoC curves use λ = 0.1. Total loss = (1 − accuracy) + 0.1 × full tokens / 1024. No fitted U-shape.',
             fontsize=8,color=MUTED)
    save(fig,output/'budget-response')


def render_latency(report,output):
    points={p['name']:p for p in report['points']};fig,ax=plt.subplots(figsize=(8.3,6.3))
    fig.subplots_adjust(left=.11,right=.94,bottom=.20,top=.76)
    headers(fig,'Accuracy per second of inference',report)
    absolute(ax,points,'full_solo_seconds','Solo latency / problem (seconds)',uncertainty=True)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,-.30),ncol=2,frameon=False)
    fig.text(.065,.025,'Includes prefix, complete answer and controller CPU time. Training batch timings are excluded.',fontsize=8,color=MUTED)
    save(fig,output/'solo-latency')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--analysis',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();report=json.loads(Path(args.analysis).read_text())
    require(report['synthetic_or_smoothed_points'] is False and not report['test_selected_operating_point'],'Only frozen measured points')
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False);configure()
    render_main(report,output);render_budget_response(report,output);render_latency(report,output)
    (output/'figure-provenance.json').write_text(json.dumps({'analysis_sha256':digest(args.analysis),
        'matplotlib_version':matplotlib.__version__,
        'analysis_role':report['role'],
        'plot_source_sha256':digest(__file__),'actual_measured_data_only':True,'jitter':False,'curve_fitting':False,
        'fixed_reference':'Upper accuracy envelope of all mixtures of the four empirical fixed-rule means; no added sampled points.',
        'connections':'Reading guides joining discrete frozen operating points; no interpolation claim',
        'figures':{p.name:digest(p) for p in sorted(output.glob('*')) if p.is_file()}},indent=2)+'\n')


if __name__=='__main__':main()
