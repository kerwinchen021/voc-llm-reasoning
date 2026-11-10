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
import numpy as np

from scripts.audit_compare_study import digest,require
from scripts.empirical_budget_envelope import envelope


def wilson(accuracy,n):
    z=1.959963984540054;denominator=1+z*z/n
    center=(accuracy+z*z/(2*n))/denominator
    half=z*math.sqrt(accuracy*(1-accuracy)/n+z*z/(4*n*n))/denominator
    return [max(0.,center-half),min(1.,center+half)]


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
        writer=csv.DictWriter(handle,fieldnames=columns);writer.writeheader()
        for point in points:
            low,high=wilson(point['accuracy'],point['query_count'])
            writer.writerow({**point,'accuracy_wilson95_low':low,'accuracy_wilson95_high':high})
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titleweight':'bold',
        'axes.labelcolor':'#233148','text.color':'#17263c','xtick.color':'#516176','ytick.color':'#516176',
        'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(14.4,7.5),sharex=True,sharey=True)
    fig.subplots_adjust(left=.075,right=.88,top=.77,bottom=.24,wspace=.13)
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
            observed=[p for p in points if p['configuration_id'].startswith(model+'::')]
            feasible=[p for p in observed if p['request_latency_mean_seconds']<=panel['mean_latency_cap_seconds']+1e-8]
            excluded=[p for p in observed if p not in feasible]
            if feasible:ax.scatter([p['full_generated_tokens'] for p in feasible],[p['accuracy']*100 for p in feasible],
                marker=marker_map[model],s=34,facecolors='white',edgecolors='#34445a',linewidths=.85,zorder=4)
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
    bar.outline.set_visible(False)
    handles=[Line2D([0],[0],color='#3685ba',lw=1.4,label='Measured-set budget envelope'),
        Line2D([0],[0],color='#c93843',lw=2.7,label='Best accuracy at each budget')]
    handles += [Line2D([0],[0],marker=marker_map[m],linestyle='none',markerfacecolor='white',
        markeredgecolor='#34445a',label=m.removeprefix('Qwen/')) for m in models]
    fig.legend(handles=handles,loc='lower left',bbox_to_anchor=(.067,.122),ncol=min(5,len(handles)),
               frameon=False,fontsize=9,handlelength=2.1,columnspacing=1.8)
    fig.text(.075,.93,'What accuracy can a compute budget buy?',fontsize=23,fontweight='bold')
    fig.text(.075,.875,f'{next(iter(ns))} shared development questions · {len(models)} backbones · {len(points)} measured service configurations',
             fontsize=11,color='#607189')
    fig.text(.075,.066,'Markers are real measurements. Blue interiors and red peaks are expected mixtures of measured configurations; no fitted preference loss.',fontsize=8.5,color='#607189')
    fig.text(.075,.039,'Small development sample; no universal superiority claim. Warm-serving costs exclude model loading, disk and network; session spending is tracked separately.',fontsize=8.5,color='#607189')
    for extension in ('png','pdf','svg'):fig.savefig(output/('resource-envelopes.'+extension),dpi=300,facecolor='white')
    plt.close(fig)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();render(args.audit,args.output)


if __name__=='__main__':main()
