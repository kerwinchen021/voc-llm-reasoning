"""Analytic equal-loss contours over audited, measured token/accuracy policies.

Markers are actual held-out policy means. The background is the explicitly
chosen evaluation objective, not a fitted accuracy surface or new observations.
The registered evaluation price.1 remains the main view. Alternate prices are
preference sensitivity only and never replace an experimental endpoint.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from scripts.analyze_budget_trial import mixture_accuracy
from scripts.audit_compare_study import digest,require
from scripts.budget_gain import BUDGETS,PRICES
from scripts.plot_budget_trial import BLUE,INK,MUTED,TEAL,configure,save

PALETTE=LinearSegmentedColormap.from_list('cost_accuracy_loss',['#c5e6df','#eef4ef','#f8f2e9','#edc9b8'])


def loss(tokens,accuracy,price=.1):
    t,a=np.broadcast_arrays(np.asarray(tokens,float),np.asarray(accuracy,float))
    require(np.isfinite(t).all() and np.isfinite(a).all() and (t>=0).all() and
            ((a>=0)&(a<=1)).all() and np.isfinite(price) and price>=0,'Invalid loss units or inputs')
    return 1-a+price*t/1024


def observed(report,prefix):
    require(report['synthetic_or_smoothed_points'] is False and not report['test_selected_operating_point'],
            'Only frozen measured operating points')
    by_name={p['name']:p for p in report['points']}
    names=[f'Fixed_{b}' for b in BUDGETS]+[f'{prefix}_cap_1536_lambda_{p:g}' for p in PRICES]
    require(all(n in by_name for n in names),'Missing complete fixed budgets or full-cap price sweep')
    points=[by_name[n] for n in names]
    for p in points:
        require(abs(float(loss(p['full_generated_tokens'],p['accuracy']))-p['total_loss'])<1e-10,
                'Measured loss does not match the registered fixed price.1')
    return points


def limits(points):
    x=np.array([p['full_generated_tokens'] for p in points]);y=100*np.array([p['accuracy'] for p in points])
    dx=max(150.,np.ptp(x));dy=max(5.,np.ptp(y))
    return (max(0.,x.min()-.13*dx),x.max()+.13*dx),(max(0.,y.min()-.40*dy),min(100.,y.max()+.40*dy))


def landscape(ax,points,price,extent,labels=True,shared_color_range=None):
    xlim,ylim=extent;x=np.linspace(*xlim,440);y=np.linspace(*ylim,440)
    xx,yy=np.meshgrid(x,y);zz=loss(xx,yy/100,price)
    lo=np.floor(zz.min()/.005)*.005;hi=np.ceil(zz.max()/.005)*.005
    color_lo,color_hi=shared_color_range or (lo,hi)
    fill=ax.contourf(xx,yy,zz,levels=np.linspace(color_lo,color_hi,150),cmap=PALETTE,
                     vmin=color_lo,vmax=color_hi,zorder=0)
    minor=np.arange(lo,hi+.0025,.005);major=np.arange(np.ceil(lo/.02)*.02,hi,.02)
    ax.contour(xx,yy,zz,levels=minor,colors='#69868a',linewidths=.40,alpha=.40,zorder=1)
    contour=ax.contour(xx,yy,zz,levels=major,colors='#466872',linewidths=.72,alpha=.72,zorder=1)
    text=ax.clabel(contour,inline=True,fmt='%.2f',fontsize=8 if labels else 6.5,inline_spacing=4)
    for label in text:
        tx,ty=label.get_position()
        if not (xlim[0]+.035*(xlim[1]-xlim[0])<tx<xlim[1]-.035*(xlim[1]-xlim[0]) and
                ylim[0]+.035*(ylim[1]-ylim[0])<ty<ylim[1]-.035*(ylim[1]-ylim[0])):label.remove()
    if price==.1 and lo<.34<hi:
        reference=ax.contour(xx,yy,zz,levels=[.34],colors=TEAL,linewidths=1.2,alpha=.9,zorder=2)
        tx=xlim[0]+.68*(xlim[1]-xlim[0]);ty=100*(1+price*tx/1024-.34)
        if ylim[0]+.5<ty<ylim[1]-.5:
            ax.clabel(reference,manual=[(tx,ty)],fmt=lambda value:'Jα = 0.34',
                      fontsize=8 if labels else 6.5,colors=TEAL,inline=True)
    fixed=points[:4];candidate=points[4:]
    costs=np.array([p['full_generated_tokens'] for p in fixed]);acc=np.array([p['accuracy'] for p in fixed])
    grid=np.linspace(costs.min(),costs.max(),200)
    envelope=mixture_accuracy(np.broadcast_to(costs,(len(grid),4)),np.broadcast_to(acc,(len(grid),4)),grid)
    ax.plot(grid,100*envelope,'--',color=INK,lw=1.15,alpha=.65,zorder=3)
    ax.plot([p['full_generated_tokens'] for p in candidate],[100*p['accuracy'] for p in candidate],
            color=BLUE,lw=2.,zorder=4)
    ax.scatter(costs,100*acc,marker='s',s=60 if labels else 28,color=INK,edgecolor='white',lw=.8,zorder=5)
    ax.scatter([p['full_generated_tokens'] for p in candidate],[100*p['accuracy'] for p in candidate],
               s=64 if labels else 32,color=BLUE,edgecolor='white',lw=.8,zorder=6)
    if labels:
        offsets=[(-12,-24),(-12,13),(12,-29),(-12,-33)]
        for b,p,offset in zip(BUDGETS,fixed,offsets):
            text=f"b = {b}\nJ = {float(loss(p['full_generated_tokens'],p['accuracy'],price)):.3f}"
            ax.annotate(text,(p['full_generated_tokens'],100*p['accuracy']),xytext=offset,textcoords='offset points',
                ha='left' if b==512 else 'right',fontsize=8.5,color=INK,
                bbox={'facecolor':'white','edgecolor':'none','alpha':.88,'pad':1.8},zorder=8)
        clusters=defaultdict(list)
        for penalty,p in zip(PRICES,candidate):clusters[(p['full_generated_tokens'],100*p['accuracy'])].append(f'{penalty:g}')
        for i,((tx,ay),prices) in enumerate(clusters.items()):
            right=tx>(xlim[0]+xlim[1])/2
            ax.annotate('VoC λ = '+', '.join(prices),(tx,ay),xytext=(-10 if right else 10,15),
                textcoords='offset points',ha='right' if right else 'left',color=BLUE,fontsize=8.5,
                bbox={'facecolor':'white','edgecolor':'none','alpha':.90,'pad':1.4},zorder=9)
    ax.set(xlim=xlim,ylim=ylim,xlabel='Full generated tokens / problem')
    ax.yaxis.set_major_locator(MaxNLocator(6));ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.tick_params(length=3,pad=5);ax.set_axisbelow(True)
    return fill,{'xlim':list(map(float,xlim)),'accuracy_percent_ylim':list(map(float,ylim)),
                 'minor_loss_spacing':.005,'major_loss_spacing':.02,'grid_shape':[440,440],
                 'loss_range':[float(lo),float(hi)]}


def render(report,points,output):
    extent=limits(points);fig=plt.figure(figsize=(10.8,7.5));ax=fig.add_axes([.09,.19,.73,.57])
    cax=fig.add_axes([.86,.19,.023,.57]);fill,grid=landscape(ax,points,.1,extent)
    ax.set_ylabel('Answer accuracy (%)')
    bar=fig.colorbar(fill,cax=cax);bar.set_label('Evaluation loss Jα  ↓',labelpad=12)
    bar.locator=MaxNLocator(7);bar.update_ticks();bar.outline.set_edgecolor('#d8dfe8')
    pilot='PILOT' if report['questions']<=20 else 'SUPPLEMENTARY' if 'supplementary' in report['role'] else 'HELD-OUT'
    fig.text(.09,.965,f'VALUE OF COMPUTATION / {pilot}',color=BLUE,fontsize=8,weight='bold',va='top')
    fig.text(.09,.916,'The cost–accuracy loss landscape',fontsize=21,weight='bold',va='top')
    fig.text(.09,.858,'Jα = (1 − accuracy) + α × full generated tokens / 1024;  α = 0.1',fontsize=12,color=INK,va='top')
    fig.text(.09,.807,f"Frozen Qwen3-0.6B · GSM8K, n = {report['questions']} · measured policy means",fontsize=10,color=MUTED,va='top')
    fig.legend(handles=[Line2D([],[],marker='s',color=INK,ls='--',label='Fixed budgets b / mixtures'),
                        Line2D([],[],marker='o',color=BLUE,lw=2,label='VoC · all six full-cap prices')],
               loc='lower center',bbox_to_anchor=(.46,.085),ncol=2,frameon=False,fontsize=10)
    fig.text(.09,.047,'Markers: actual experiments. Contours: equal values of the stated loss. Lower loss lies toward the upper left.',
             color=MUTED,fontsize=8)
    fig.text(.09,.018,'Mean points shown; paired uncertainty remains in the companion trade-off figure. Final-answer allowance: 4096 tokens.',
             color=MUTED,fontsize=8)
    save(fig,output/'loss-contours')
    return grid


def render_sensitivity(report,points,output):
    fig,axes=plt.subplots(1,3,figsize=(13.8,5.6));fig.subplots_adjust(left=.065,right=.985,bottom=.22,top=.70,wspace=.18)
    extent=limits(points)
    xlim,ylim=extent
    color_range=(float(loss(xlim[0],ylim[1]/100,.05)),float(loss(xlim[1],ylim[0]/100,.2)))
    for ax,price in zip(axes,(.05,.1,.2)):
        landscape(ax,points,price,extent,labels=False,shared_color_range=color_range)
        ax.set_title(f'Evaluation α = {price:g}',loc='left',fontsize=12,pad=12)
        ax.set_xlabel('Full tokens / problem',fontsize=9);ax.tick_params(labelsize=8)
    axes[0].set_ylabel('Answer accuracy (%)')
    for ax in axes[1:]:ax.tick_params(labelleft=False)
    fig.text(.065,.95,'How compute preferences change equal-loss contours',fontsize=20,weight='bold',va='top')
    fig.text(.065,.875,f"Same measured points · n = {report['questions']} · Jα = (1 − accuracy) + α × tokens / 1024",fontsize=11,color=MUTED)
    fig.legend(handles=[Line2D([],[],marker='s',color=INK,ls='--',label='Fixed budgets / mixtures'),
                        Line2D([],[],marker='o',color=BLUE,lw=2,label='VoC · all six full-cap prices')],
               loc='lower center',bbox_to_anchor=(.5,.085),ncol=2,frameon=False)
    fig.text(.065,.025,'Preference sensitivity only; common loss color scale. Registered evaluation α = 0.1. Policy λ and observed points stay fixed.',
             color=MUTED,fontsize=8)
    save(fig,output/'loss-contours-preference-sensitivity')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis',required=True);parser.add_argument('--audits',required=True,nargs='+')
    parser.add_argument('--output',required=True);parser.add_argument('--candidate',default='BudgetVoC',choices=('BudgetVoC','FullBudgetVoC'))
    args=parser.parse_args();report=json.loads(Path(args.analysis).read_text())
    expected=report['audit_sha256'];expected=set(expected.values()) if isinstance(expected,dict) else {expected}
    expected.update(v['audit_sha256'] for v in report.get('secondary_choice_seals',{}).values())
    require({digest(p) for p in args.audits}==expected and all(json.loads(Path(p).read_text())['status']=='passed' for p in args.audits),
            'Analysis must match passed integrity audits')
    points=observed(report,args.candidate);output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    configure();grid=render(report,points,output);render_sensitivity(report,points,output)
    records=[{'name':p['name'],'full_generated_tokens':p['full_generated_tokens'],'accuracy':p['accuracy'],
              'evaluation_price':.1,'loss':float(loss(p['full_generated_tokens'],p['accuracy']))} for p in points]
    with (output/'measured-points.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(records[0]),lineterminator='\n');writer.writeheader();writer.writerows(records)
    metadata={'role':report['role'],'questions':report['questions'],'evaluation_price':.1,
        'objective':'J=(1-accuracy_fraction)+price*full_generated_tokens/1024','primary_evaluation_weight_changed':False,
        'contours':'Analytic preference geometry; no estimated accuracy surface or added observations',
        'display_scope':'All four fixed budgets and all six full-cap candidate prices; other families/caps remain in the source analysis',
        'grid':grid,'measured_points':records,'analysis_sha256':digest(args.analysis),
        'audit_sha256':report['audit_sha256'],'secondary_choice_seals':report.get('secondary_choice_seals',{}),
        'candidate_family':args.candidate,'source_sha256':digest(__file__),'matplotlib_version':matplotlib.__version__,
        'figures':{p.name:digest(p) for p in sorted(output.glob('*')) if p.is_file()}}
    (output/'provenance.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'questions':report['questions'],'actual_policy_points':len(points),'evaluation_weight':.1,'synthetic_observations':False}))


if __name__=='__main__':main()
