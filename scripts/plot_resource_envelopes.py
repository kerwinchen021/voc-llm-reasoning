"""Plot audited physical-dollar/latency envelopes without fitting a desired shape."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter,NullLocator
import numpy as np

from scripts.audit_compare_study import digest,require
from scripts.empirical_budget_envelope import envelope


def wilson(accuracy,n):
    z=1.959963984540054;denominator=1+z*z/n
    center=(accuracy+z*z/(2*n))/denominator
    half=z*math.sqrt(accuracy*(1-accuracy)/n+z*z/(4*n*n))/denominator
    return [max(0.,center-half),min(1.,center+half)]


def measured_frontier(points,field):
    """Discrete configurations under an at-most resource cap; no mixing."""
    ordered=sorted(points,key=lambda p:(p[field],-p['accuracy'],p['configuration_id']))
    frontier=[];best=-1.
    for point in ordered:
        if point['accuracy']>best+1e-12:
            frontier.append(point);best=point['accuracy']
    return frontier


def measured_only_figure(points,models,output):
    """Companion figure: actual observations and pure-configuration frontiers."""
    fig,axes=plt.subplots(1,3,figsize=(15.8,6.3))
    fig.subplots_adjust(left=.065,right=.94,top=.75,bottom=.32,wspace=.3)
    palette=['#3c6e95','#8765a9','#b48a35'];markers=['o','D','^']
    colors={m:palette[i%3] for i,m in enumerate(models)}
    glyphs={m:markers[i%3] for i,m in enumerate(models)}
    norm=plt.Normalize(min(p['accuracy'] for p in points)*100,max(p['accuracy'] for p in points)*100)
    for ax in axes:
        ax.set_facecolor('#fbfcfe');ax.grid(color='#e3e9f0',linewidth=.65);ax.set_axisbelow(True)
        ax.spines['left'].set_color('#b8c3d1');ax.spines['bottom'].set_color('#b8c3d1')
    for point in points:
        mid,policy=point['configuration_id'].split('::')
        learned=policy.startswith(('BudgetVoC_','FullBudgetVoC_'))
        marker='*' if policy.startswith('FullBudgetVoC_') else ('P' if learned else glyphs[mid])
        size=85 if marker=='*' else (52 if learned else 35)
        color='#12888a' if learned else colors[mid]
        cost=point['gpu_usd_per_query']*1000;latency=point['request_latency_mean_seconds'];accuracy=point['accuracy']*100
        axes[0].scatter(cost,accuracy,marker=marker,s=size,color=color,edgecolors='white',linewidths=.6,zorder=4)
        axes[1].scatter(latency,accuracy,marker=marker,s=size,color=color,edgecolors='white',linewidths=.6,zorder=4)
        axes[2].scatter(cost,latency,c=[accuracy],cmap='viridis',norm=norm,marker=marker,s=size,
                        edgecolors='#34445a',linewidths=.4,zorder=4)
    for ax,field,scale in [(axes[0],'gpu_usd_per_query',1000),(axes[1],'request_latency_mean_seconds',1)]:
        frontier=measured_frontier(points,field)
        x=[p[field]*scale for p in frontier];y=[p['accuracy']*100 for p in frontier]
        maximum=max(p[field]*scale for p in points)
        ax.step([*x,maximum],[*y,y[-1]],where='post',color='#c93843',linewidth=2.,zorder=3)
        ax.set_ylabel('Answer accuracy (%)')
        ax.set_ylim(max(0,min(p['accuracy']*100 for p in points)-4),min(102,max(p['accuracy']*100 for p in points)+4))
    axes[0].set_title('A   Accuracy versus GPU expense',loc='left',fontsize=11,pad=15)
    axes[1].set_title('B   Accuracy versus response time',loc='left',fontsize=11,pad=15)
    axes[2].set_title('C   Money and waiting time together',loc='left',fontsize=11,pad=15)
    axes[0].set_xlabel('GPU cost (USD / 1,000 questions)',labelpad=10)
    axes[1].set_xlabel('Mean request latency (seconds)',labelpad=10)
    axes[2].set_xlabel('GPU cost (USD / 1,000 questions)',labelpad=10)
    axes[2].set_ylabel('Mean request latency (seconds)')
    color_ax=fig.add_axes([.96,.30,.01,.40]);bar=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap='viridis'),cax=color_ax)
    bar.set_label('Accuracy (%)',labelpad=9);bar.outline.set_visible(False)
    handles=[Line2D([0],[0],marker=glyphs[m],color=colors[m],linestyle='none',label=m.removeprefix('Qwen/')) for m in models]
    handles += [Line2D([0],[0],marker='P',color='#12888a',linestyle='none',label='VoC: original'),
        Line2D([0],[0],marker='*',markersize=10,color='#12888a',linestyle='none',label='VoC: full-budget'),
        Line2D([0],[0],color='#c93843',lw=2.,label='Best measured single configuration')]
    fig.legend(handles=handles,loc='lower left',bbox_to_anchor=(.056,.125),ncol=3,frameon=False,fontsize=9,columnspacing=2.)
    fig.text(.065,.92,'The measured cost of an answer',fontsize=23,fontweight='bold')
    fig.text(.065,.86,f'{points[0]["query_count"]} shared development questions · every marker is an actual service configuration',
             fontsize=11,color='#607189')
    fig.text(.065,.055,'Red steps select among real configurations within a resource cap; there are no mixed-model performance points in this figure.',fontsize=8.5,color='#607189')
    fig.text(.065,.028,'Exploratory small-sample means. Pointwise accuracy intervals are in measurements.csv; session setup, idle, storage and network costs are reported separately.',fontsize=8.5,color='#607189')
    for extension in ('png','pdf','svg'):
        path=output/('measured-cost-accuracy.'+extension)
        fig.savefig(path,dpi=300,facecolor='white')
        if extension=='svg':path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
    plt.close(fig)


def render(audit_path,output,curve_count=18,grid_count=161):
    audit_path=Path(audit_path);output=Path(output);data=json.loads(audit_path.read_text())
    require(data['status']=='passed' and data['raw_files_rewritten'] is False,'Need an audited real benchmark')
    points=data['summary']['configurations'];require(len(points)>=6,'Insufficient measured configuration coverage')
    require(all(p['dollar_rates_supplied'] and p['gpu_usd_per_query']>0 for p in points),'Need verified positive GPU-dollar costs')
    ns={p['query_count'] for p in points};require(len(ns)==1,'Cohort size differs between configurations')
    models=sorted({p['configuration_id'].split('::')[0] for p in points})
    tokens=np.array([p['full_generated_tokens'] for p in points]);costs=np.array([p['gpu_usd_per_query'] for p in points])
    require(costs.max()>costs.min(),'No distinct measured dollar budgets')
    latencies=np.array([p['request_latency_mean_seconds'] for p in points])
    require(len(set(zip(tokens,[p['accuracy'] for p in points])))>=6,'Too few distinct measured coordinates for dense envelopes')
    require(curve_count>=3 and grid_count>=20,'Need enough resource levels and token positions')
    caps=np.geomspace(costs.min(),costs.max(),curve_count)
    latency_caps=[float(np.quantile(latencies,.5)),float(latencies.max())]
    grid=np.unique(np.r_[np.linspace(tokens.min(),tokens.max(),grid_count),tokens])
    output.mkdir(parents=True,exist_ok=False)
    panels=[]
    for cap in latency_caps:
        curves=[envelope(points,float(c),cap,grid) for c in caps]
        # A continuous LP peak can lie between grid positions. Include that
        # exact feasible optimum so its red marker meets its own blue curve.
        for curve in curves:
            peak=curve['peak']
            if peak is not None:
                curve['curve'].append({'token_target':peak['full_generated_tokens'],'optimum':peak})
                curve['curve'].sort(key=lambda row:row['token_target'])
        panels.append({'mean_latency_cap_seconds':cap,'envelopes':curves})
        print(json.dumps({'latency_cap_seconds':cap,'resource_curves_computed':len(curves)}),flush=True)
    report={'source_audit_sha256':digest(audit_path),'points':points,'panels':panels,
        'models':models,'questions_per_configuration':next(iter(ns)),
        'preference_loss_defined':False,'fitted_u_shape':False,'synthetic_measurements_added':False,
        'blue_lines':'Best sample-mean accuracy at each exact mean token count under GPU-dollar and mean-latency caps; expected random mixtures of measured configurations.',
        'red_line':'Sample-optimal peaks of those same constrained envelopes, with deterministic minimum-cost/token tie resolution.',
        'serving_assumption':'Expected mixtures assume warm separate serving pools and ignore model-switch/loading overhead; these interior points are not new measured or independently validated controllers.',
        'uncertainty':'Small exploratory development cohort. Pointwise Wilson accuracy intervals are in measurements.csv; no unsupported batch-cost intervals or superiority claim.',
        'source_sha256':digest(__file__)}
    (output/'envelopes.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    columns=list(points[0])+['accuracy_wilson95_low','accuracy_wilson95_high']
    with (output/'measurements.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=columns,lineterminator='\n');writer.writeheader()
        for point in points:
            low,high=wilson(point['accuracy'],point['query_count'])
            writer.writerow({**point,'accuracy_wilson95_low':low,'accuracy_wilson95_high':high})
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titleweight':'bold',
        'axes.labelcolor':'#233148','text.color':'#17263c','xtick.color':'#516176','ytick.color':'#516176',
        'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(14.4,7.5),sharex=True,sharey=True)
    fig.subplots_adjust(left=.075,right=.88,top=.77,bottom=.30,wspace=.13)
    norm=LogNorm(vmin=costs.min()*1000,vmax=costs.max()*1000)
    cmap=ListedColormap(plt.get_cmap('Blues')(np.linspace(.23,.95,256)))
    markers=['o','D','^','s'];marker_map={m:markers[i%len(markers)] for i,m in enumerate(models)}
    for index,(ax,panel) in enumerate(zip(axes,panels)):
        ax.set_facecolor('#fbfcfe');ax.grid(color='#e3e9f0',linewidth=.65);ax.set_axisbelow(True)
        peaks=[]
        for curve in panel['envelopes']:
            xy=[(r['token_target'],r['optimum']['accuracy']*100) if r['optimum'] is not None else
                (r['token_target'],np.nan) for r in curve['curve']]
            ax.plot(*np.array(xy).T,color=cmap(float(norm(curve['cost_cap']*1000))),
                    linewidth=1.,alpha=.9,zorder=2)
            if curve['peak'] is not None:peaks.append(curve['peak'])
        if peaks:
            ax.plot([p['full_generated_tokens'] for p in peaks],[p['accuracy']*100 for p in peaks],
                    color='#c93843',linewidth=2.7,zorder=5)
            selected=np.unique(np.linspace(0,len(peaks)-1,min(4,len(peaks))).astype(int))
            for j in selected:
                p=peaks[j];ax.scatter(p['full_generated_tokens'],p['accuracy']*100,s=40,
                    color='#c93843',edgecolor='white',linewidth=.8,zorder=6)
        for model in models:
            observed=[p for p in points if p['configuration_id'].startswith(model+'::Fixed_')]
            feasible=[p for p in observed if p['request_latency_mean_seconds']<=panel['mean_latency_cap_seconds']+1e-8]
            excluded=[p for p in observed if p not in feasible]
            if feasible:ax.scatter([p['full_generated_tokens'] for p in feasible],[p['accuracy']*100 for p in feasible],
                marker=marker_map[model],s=34,facecolors='white',edgecolors='#34445a',linewidths=.85,zorder=4)
            if excluded:ax.scatter([p['full_generated_tokens'] for p in excluded],[p['accuracy']*100 for p in excluded],
                marker='x',s=20,color='#b9c2ce',linewidths=.8,zorder=1)
        for prefix,marker,filled in [('BudgetVoC_','P',False),('FullBudgetVoC_','*',True)]:
            observed=[p for p in points if p['configuration_id'].split('::')[1].startswith(prefix)]
            feasible=[p for p in observed if p['request_latency_mean_seconds']<=panel['mean_latency_cap_seconds']+1e-8]
            excluded=[p for p in observed if p not in feasible]
            if feasible:ax.scatter([p['full_generated_tokens'] for p in feasible],[p['accuracy']*100 for p in feasible],
                marker=marker,s=85 if filled else 55,facecolors='#12888a' if filled else 'white',
                edgecolors='#12888a',linewidths=1.,zorder=7)
            if excluded:ax.scatter([p['full_generated_tokens'] for p in excluded],[p['accuracy']*100 for p in excluded],
                marker='x',s=20,color='#b9c2ce',linewidths=.8,zorder=1)
        label='Tighter response budget' if index==0 else 'All measured response times allowed'
        ax.set_title(f'{chr(65+index)}   {label}',loc='left',fontsize=11,pad=26)
        ax.text(0,1.025,f'Mean latency ≤ {panel["mean_latency_cap_seconds"]:.1f} s / request',
                transform=ax.transAxes,fontsize=9,color='#607189')
        ax.set_xlabel('Mean generated tokens per question',labelpad=10)
        ax.spines['left'].set_color('#b8c3d1');ax.spines['bottom'].set_color('#b8c3d1')
    ys=[p['accuracy']*100 for p in points];axes[0].set_ylim(max(0,min(ys)-4),min(102,max(ys)+4))
    axes[0].set_ylabel('Answer accuracy (%)',labelpad=12)
    color_ax=fig.add_axes([.905,.285,.013,.43]);bar=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=color_ax)
    bar.set_label('GPU budget cap (USD / 1,000 questions)',labelpad=11)
    bar.set_ticks(np.geomspace(costs.min()*1000,costs.max()*1000,5))
    bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda value,_:f'{value:.3g}'))
    bar.ax.yaxis.set_minor_locator(NullLocator())
    bar.outline.set_visible(False)
    handles=[Line2D([0],[0],color='#3685ba',lw=1.4,label='Measured-set budget envelope'),
        Line2D([0],[0],color='#c93843',lw=2.7,label='Measured-set optimum (expected mix)')]
    handles += [Line2D([0],[0],marker=marker_map[m],linestyle='none',markerfacecolor='white',
        markeredgecolor='#34445a',label=m.removeprefix('Qwen/')) for m in models]
    handles += [Line2D([0],[0],marker='P',linestyle='none',markerfacecolor='white',markeredgecolor='#12888a',
        label='VoC: original'),Line2D([0],[0],marker='*',markersize=10,linestyle='none',
        markerfacecolor='#12888a',markeredgecolor='#12888a',label='VoC: full-budget')]
    fig.legend(handles=handles,loc='lower left',bbox_to_anchor=(.067,.122),ncol=4,
               frameon=False,fontsize=9,handlelength=2.1,columnspacing=1.8)
    fig.text(.075,.93,'What accuracy can a compute budget buy?',fontsize=23,fontweight='bold')
    fig.text(.075,.875,f'{next(iter(ns))} shared development questions · {len(models)} backbones · {len(points)} measured service configurations',
             fontsize=11,color='#607189')
    fig.text(.075,.066,'Markers are real measurements. Blue interiors and red peaks are expected mixtures of measured configurations; no fitted preference loss.',fontsize=8.5,color='#607189')
    fig.text(.075,.039,'Small development sample; no universal superiority claim. Warm-serving costs exclude model loading, disk and network; session spending is tracked separately.',fontsize=8.5,color='#607189')
    for extension in ('png','pdf','svg'):
        path=output/('resource-envelopes.'+extension)
        fig.savefig(path,dpi=300,facecolor='white')
        if extension=='svg':path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
    plt.close(fig)
    measured_only_figure(points,models,output)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();render(args.audit,args.output)


if __name__=='__main__':main()
