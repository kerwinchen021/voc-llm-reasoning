"""Equal-quality, equal-budget and joint-dollar/time views of real service data.

Interior frontiers are expected mixtures of measured configurations. No fitted
scaling law, synthetic measurement or superiority assumption is introduced.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter,LogLocator,NullLocator
import matplotlib.patheffects as path_effects
import numpy as np

from scripts.audit_compare_study import digest,require
from scripts.empirical_budget_envelope import solve
from scripts.plot_comparison import fixed_mixture_envelope
from scripts.plot_gain_study import minimum_cost_at_quality
from scripts.plot_budget_trial import configure,save,style,INK,MUTED,BLUE,TEAL,GOLD,ROSE

METRICS={'gpu_usd_per_query':('GPU cost (USD / 1,000 questions)',1000.),
         'request_latency_mean_seconds':('Mean request latency (seconds)',1.)}


def resource_axis(ax,values,axis):
    """Resolve multiplicative resource ranges while retaining every observation."""
    require(min(values)>0,'Log resource display requires positive measurements')
    target=getattr(ax,axis+'axis')
    getattr(ax,'set_'+axis+'scale')('log')
    getattr(ax,'set_'+axis+'lim')(min(values)*.9,max(values)*1.1)
    target.set_major_locator(LogLocator(base=10,subs=(1,2,5),numticks=10))
    target.set_major_formatter(FuncFormatter(lambda value,_:f'{value:g}'))
    target.set_minor_locator(NullLocator())


def groups_for(points):
    groups={}
    for p in points:
        mid,policy=p['configuration_id'].split('::');slug=mid.removeprefix('Qwen/Qwen3-')
        group='Fixed '+slug if policy.startswith('Fixed_') else (
            'Original VoC 0.6B' if policy.startswith('BudgetVoC_') else 'Full-budget VoC 0.6B')
        require(policy.startswith(('Fixed_','BudgetVoC_','FullBudgetVoC_')),'Unexpected resource policy family')
        groups.setdefault(group,[]).append(p)
    require('Full-budget VoC 0.6B' in groups,'Missing trained candidate measurements')
    baseline_rows=[p for key,rows in groups.items() if key!='Full-budget VoC 0.6B' for p in rows]
    groups['Same-backbone baselines']=[p for p in baseline_rows if p['configuration_id'].startswith('Qwen/Qwen3-0.6B::')]
    groups['All measured baselines']=baseline_rows
    return groups


def frontier(rows,metric,grid,inverse=False):
    c=np.array([p[metric] for p in rows]);a=np.array([p['accuracy'] for p in rows])
    if inverse:return [float(minimum_cost_at_quality(c[:,None],a[:,None],float(q))[0]) for q in grid]
    return fixed_mixture_envelope(np.repeat(c[:,None],len(grid),axis=1),np.repeat(a[:,None],len(grid),axis=1),np.asarray(grid))


def appearance(name):
    if name=='Full-budget VoC 0.6B':return BLUE,'*',2.4
    if name=='Original VoC 0.6B':return TEAL,'P',1.4
    if name=='All measured baselines':return INK,None,1.8
    if name=='Same-backbone baselines':return '#72577d',None,1.5
    return {'Fixed 0.6B':(MUTED,'o',1.1),'Fixed 1.7B':(ROSE,'D',1.1),'Fixed 4B':(GOLD,'^',1.1)}[name]


def banner(fig,title,n):
    fig.text(.065,.965,'VALUE OF COMPUTATION / MEASURED RESOURCE STUDY',va='top',fontsize=8,color=BLUE,weight='bold')
    fig.text(.065,.91,title,va='top',fontsize=23,weight='bold')
    fig.text(.065,.84,f'{n} shared development questions · real T4 service configurations · dollars and waiting time kept separate',fontsize=10,color=MUTED)


def surface(rows,cost_grid,latency_grid):
    values=[]
    for latency in latency_grid:
        line=[]
        for cost in cost_grid:
            optimum=solve(rows,float(cost),float(latency))
            line.append(None if optimum is None else optimum['accuracy'])
        values.append(line)
    return values


def render(audit_path,output,grid_count=45):
    audit_path=Path(audit_path);audit=json.loads(audit_path.read_text());output=Path(output)
    require(audit['status']=='passed' and audit['raw_files_rewritten'] is False,'Require audited real measurements')
    points=audit['summary']['configurations'];groups=groups_for(points);n=points[0]['query_count']
    require(all(p['query_count']==n and p['dollar_rates_supplied'] and p['gpu_usd_per_query']>0 for p in points),
            'Require same cohort and verified dollar accounting')
    configure();output.mkdir(parents=True,exist_ok=False);exports=[]
    for inverse,stem,title in [(True,'equal-accuracy','The price and waiting time of the same accuracy'),
                               (False,'equal-resources','Accuracy under the same money or time budget')]:
        fig,axes=plt.subplots(1,2,figsize=(14.,7.2));fig.subplots_adjust(left=.065,right=.97,bottom=.25,top=.73,wspace=.29)
        banner(fig,title,n)
        for ax,(metric,(label,scale)) in zip(axes,METRICS.items()):
            style(ax)
            grid=np.unique(np.r_[np.linspace(0,1,101),[p['accuracy'] for p in points]]) if inverse else np.unique(
                np.r_[np.linspace(min(p[metric] for p in points),max(p[metric] for p in points),121),[p[metric] for p in points]])
            for group,rows in groups.items():
                color,marker,lw=appearance(group);values=frontier(rows,metric,grid,inverse)
                ax.plot(grid*100 if inverse else grid*scale,np.array(values)*scale if inverse else np.array(values)*100,
                    color=color,lw=lw,ls='-' if 'Full-budget' in group else '--',label=group,zorder=4 if 'Full-budget' in group else 2)
                if marker:
                    ax.scatter([100*p['accuracy'] if inverse else scale*p[metric] for p in rows],
                        [scale*p[metric] if inverse else 100*p['accuracy'] for p in rows],marker=marker,
                        s=65 if 'VoC' in group else 30,color=color,edgecolors='white',linewidths=.6,zorder=5)
                exports.append({'view':stem,'metric':metric,'group':group,
                    'grid':[float(v) for v in grid],'values':[float(v) if np.isfinite(v) else None for v in values]})
            if inverse:
                ax.set_xlabel('Required answer accuracy (%)');ax.set_ylabel(label)
                ax.set_xlim(max(0.,100*min(p['accuracy'] for p in points)-3),100*max(p['accuracy'] for p in points)+1.2)
                resource_axis(ax,[scale*p[metric] for p in points],'y')
            else:ax.set_xlabel(label+' budget');ax.set_ylabel('Best attainable accuracy (%)')
            if not inverse:
                resource_axis(ax,[scale*p[metric] for p in points],'x')
                ax.set_ylim(max(0.,100*min(p['accuracy'] for p in points)-3),101.2)
        handles=[Line2D([],[],color=appearance(g)[0],marker=appearance(g)[1],lw=appearance(g)[2],
                       ls='-' if 'Full-budget' in g else '--',label=g) for g in groups]
        fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.10),ncol=3,frameon=False,fontsize=9)
        fig.text(.065,.055,'Dots are measured configurations. Resource axes are logarithmic. Curves are sample-estimated expected mixtures with warm serving pools.',fontsize=8,color=MUTED)
        fig.text(.065,.028,'Exploratory small development cohort. Accuracy intervals are in the measurement CSV; insufficient independent batch blocks for precise cost/time intervals.',fontsize=8,color=MUTED)
        save(fig,output/stem)
    # Actual allocation measurements define both axes; no preference loss J.
    costs=np.unique(np.r_[np.geomspace(min(p['gpu_usd_per_query'] for p in points),
        max(p['gpu_usd_per_query'] for p in points),grid_count),[p['gpu_usd_per_query'] for p in points]])
    latencies=np.unique(np.r_[np.geomspace(min(p['request_latency_mean_seconds'] for p in points),
        max(p['request_latency_mean_seconds'] for p in points),grid_count),[p['request_latency_mean_seconds'] for p in points]])
    reference=surface(groups['Same-backbone baselines'],costs,latencies)
    print('JOINT_REFERENCE_SURFACE_COMPLETE',flush=True)
    all_reference=surface(groups['All measured baselines'],costs,latencies)
    print('JOINT_ALL_BACKBONES_SURFACE_COMPLETE',flush=True)
    candidate=surface(groups['Full-budget VoC 0.6B'],costs,latencies)
    print('JOINT_VOC_SURFACE_COMPLETE',flush=True)
    b=np.array([[np.nan if v is None else v for v in row] for row in candidate])
    for raw,stem,label in [(reference,'joint-resources','Same-backbone 0.6B baselines'),
                           (all_reference,'joint-resources-all-backbones','All measured backbones / baselines')]:
        a=np.array([[np.nan if v is None else v for v in row] for row in raw]);gap=100*(b-a)
        fig,axes=plt.subplots(1,3,figsize=(17.,8.),sharex=True,sharey=True)
        fig.subplots_adjust(left=.065,right=.97,bottom=.31,top=.73,wspace=.38);banner(fig,'Where is the best accuracy for a money and time budget?',n)
        xx,yy=np.meshgrid(costs*1000,latencies)
        color_low=5*np.floor(100*min(p['accuracy'] for p in points)/5)
        levels=np.linspace(color_low,100,17)
        for ax,z,title in zip(axes[:2],(100*a,100*b),('A   '+label,'B   Full-budget VoC, 0.6B')):
            filled=ax.contourf(xx,yy,np.ma.masked_invalid(z),levels=levels,cmap='Blues',vmin=color_low,vmax=100)
            if np.isfinite(z).any() and np.nanmax(z)-np.nanmin(z)>.1:
                iso_levels=np.linspace(np.nanmin(z),np.nanmax(z),7)[1:-1]
                lines=ax.contour(xx,yy,np.ma.masked_invalid(z),levels=iso_levels,colors='#244e78',linewidths=.75)
                labels=ax.clabel(lines,fmt=lambda v:f'{v:.1f}%',fontsize=7,inline=True)
                for text in labels:text.set_path_effects([path_effects.withStroke(linewidth=2,foreground='white')])
            ax.set_title(title,loc='left',fontsize=10.5,pad=15)
        accuracy_bar=fig.colorbar(filled,ax=axes[:2],fraction=.025,pad=.025,shrink=.95)
        accuracy_bar.set_label('Expected-mix sample accuracy (%)')
        finite=gap[np.isfinite(gap)];limit=max(1.,float(np.max(np.abs(finite)))) if finite.size else 1.
        mesh=axes[2].pcolormesh(xx,yy,np.ma.masked_invalid(gap),cmap='RdBu',norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit),shading='nearest')
        bar=fig.colorbar(mesh,ax=axes[2],fraction=.046,pad=.04);bar.set_label('VoC − baseline accuracy (pp)')
        axes[2].set_title('C   Advantage at both same resource caps',loc='left',fontsize=10.5,pad=15)
        for ax in axes:
            for group,rows in groups.items():
                if group in ('All measured baselines','Same-backbone baselines'):continue
                if stem=='joint-resources':rows=[p for p in rows if p['configuration_id'].startswith('Qwen/Qwen3-0.6B::')]
                color,marker,lw=appearance(group)
                ax.scatter([p['gpu_usd_per_query']*1000 for p in rows],[p['request_latency_mean_seconds'] for p in rows],
                    marker=marker,s=42 if 'VoC' in group else 24,facecolors='#ce3c48' if 'Full-budget' in group else 'white',
                    edgecolors='#ce3c48' if 'Full-budget' in group else '#475569',linewidths=.7,zorder=5)
            ax.set_xlabel('GPU cost budget (USD / 1,000 questions)');ax.set_facecolor('#f1f3f7')
            resource_axis(ax,(costs*1000).tolist(),'x');resource_axis(ax,latencies.tolist(),'y')
        axes[0].set_ylabel('Mean response-time budget (seconds)')
        handles=[]
        for group in groups:
            if group in ('All measured baselines','Same-backbone baselines'):continue
            if stem=='joint-resources' and group in ('Fixed 1.7B','Fixed 4B'):continue
            color,marker,_=appearance(group)
            handles.append(Line2D([],[],ls='none',marker=marker,markersize=8,
                markerfacecolor='#ce3c48' if 'Full-budget' in group else 'white',
                markeredgecolor='#ce3c48' if 'Full-budget' in group else '#475569',label=group))
        fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.18),ncol=5,frameon=False,fontsize=9)
        fig.text(.065,.135,'Blue contours: equal expected sample accuracy under both caps. Red stars: measured VoC. Both resource axes use logarithmic scales.',fontsize=8.5,color=MUTED)
        fig.text(.065,.100,'Gray areas are infeasible/unmeasured. Interiors are sample-estimated mixtures, not additional observations or validated routing policies.',fontsize=8.5,color=MUTED)
        fig.text(.065,.065,'Warm serving pools, zero model-switch loading/idle overhead. No parametric scaling-law fit, fabricated points or universal superiority claim.',fontsize=8.5,color=MUTED)
        save(fig,output/stem)
    equal_quality=[];equal_budget=[]
    candidate_rows=groups['Full-budget VoC 0.6B']
    for metric in METRICS:
        for baseline in ('Same-backbone baselines','All measured baselines'):
            for target in (.6,.7,.8):
                ours=frontier(candidate_rows,metric,[target],True)[0]
                other=frontier(groups[baseline],metric,[target],True)[0]
                equal_quality.append({'metric':metric,'target_accuracy':target,'baseline':baseline,
                    'voc_cost':ours if np.isfinite(ours) else None,'baseline_cost':other if np.isfinite(other) else None,
                    'saving_percent':100*(1-ours/other) if np.isfinite([ours,other]).all() and other>0 else None,
                    'bootstrap_95':None,'uncertainty_note':'Too few independent batch blocks for precise cost/time inference.'})
            for point in candidate_rows:
                other=frontier(groups[baseline],metric,[point[metric]])[0]
                equal_budget.append({'metric':metric,'configuration_id':point['configuration_id'],
                    'resource_cap':point[metric],'baseline':baseline,'voc_accuracy':point['accuracy'],
                    'baseline_accuracy':float(other) if np.isfinite(other) else None,
                    'advantage_pp':100*(point['accuracy']-float(other)) if np.isfinite(other) else None,
                    'scope':'Measured candidate versus descriptive baseline mixture at its sample-mean cost.'})
    proof={'source_audit_sha256':digest(audit_path),'source_sha256':digest(__file__),'questions':n,
        'groups':{k:[p['configuration_id'] for p in v] for k,v in groups.items()},'curves':exports,
        'joint_surface':{'gpu_usd_caps':costs.tolist(),'mean_latency_caps_seconds':latencies.tolist(),
                         'same_backbone_baselines_accuracy':reference,'all_baselines_accuracy':all_reference,
                         'full_budget_voc_accuracy':candidate},
        'equal_quality_contrasts':equal_quality,'equal_budget_contrasts':equal_budget,
        'scope':'Exploratory sample-estimated expected mixtures; not a fitted scaling law or validated routing controller.',
        'resource_axis_scale':'logarithmic; joint grids include every measured resource coordinate plus geometric samples',
        'infeasible_points_retained':True,'preference_loss_defined':False,'new_measurements_invented':False,
        'figures':{p.name:digest(p) for p in sorted(output.glob('*'))}}
    (output/'comparison-provenance.json').write_text(json.dumps(proof,indent=2,allow_nan=False)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--audit',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();render(args.audit,args.output)


if __name__=='__main__':main()
