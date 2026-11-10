"""Publication-style three-experiment views from audited real batch measurements."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.optimize import linprog

from scripts.analyze_batch_tradeoff import one_dimensional
from scripts.audit_compare_study import digest, require
from scripts.plot_budget_trial import configure, style, save, INK, MUTED, BLUE, TEAL, GOLD, ROSE
from scripts.plot_resource_comparisons import resource_axis

STYLES = {'Fixed budgets': (MUTED, 'o'), 'Original VoC': (TEAL, 'P'),
          'Refit token VoC': (GOLD, 'D'), 'Accuracy only': (ROSE, 'X'),
          'Batch VoC': (BLUE, '*'), 'All baselines': (INK, None)}
METRICS = {'gpu_usd_per_query': ('GPU cost (USD / 1,000 questions)', 1000.),
           'request_latency_mean_seconds': ('Mean response time (seconds)', 1.)}


def banner(fig, title, data, subtitle=None):
    fig.text(.065, .97, 'VALUE OF COMPUTATION / CONTROLLED RESOURCE EXPERIMENTS', fontsize=8, color=BLUE, weight='bold', va='top')
    fig.text(.065, .915, title, fontsize=22, weight='bold', va='top')
    fig.text(.065, .845, subtitle or f"{data['questions']} fresh held-out questions · 59 real configurations · frozen Qwen3-0.6B / {data['gpu_model']}", fontsize=10, color=MUTED)


def legend(fig, names, y=.10, ncol=3, candidate_color=None,extra_handles=()):
    handles=[]
    for name in names:
        color, marker=STYLES[name]
        if candidate_color is not None and name=='Batch VoC':color=candidate_color
        handles.append(Line2D([],[],color=color,marker=marker,markersize=9 if name=='Batch VoC' else 6,
            lw=2.3 if name=='Batch VoC' else 1.2,ls='--' if name=='All baselines' else '-',label=name))
    fig.legend(handles=[*handles,*extra_handles],loc='lower center',bbox_to_anchor=(.5,y),ncol=ncol,frameon=False,fontsize=9)


def footers(fig, line1, line2, y=.045):
    fig.text(.065,y,line1,fontsize=8,color=MUTED)
    fig.text(.065,y-.027,line2,fontsize=8,color=MUTED)


def finite_list(values):
    return [float(v) if np.isfinite(v) else None for v in values]


def one_dimensional_figures(data, points, groups, output):
    curves=[]
    for inverse,stem,title in ((True,'experiment-1-equal-accuracy','01  |  The resources needed for the same accuracy'),
                               (False,'experiment-2-equal-budget','02  |  The accuracy delivered by the same budget')):
        fig,axes=plt.subplots(1,2,figsize=(14.5,7.4));fig.subplots_adjust(left=.065,right=.97,top=.74,bottom=.26,wspace=.28)
        banner(fig,title,data)
        for ax,(metric,(label,scale)) in zip(axes,METRICS.items()):
            style(ax)
            grid=np.unique(np.r_[np.linspace(min(p['accuracy'] for p in points),max(p['accuracy'] for p in points),201),[p['accuracy'] for p in points]]) if inverse else np.unique(np.r_[np.geomspace(min(p[metric] for p in points),max(p[metric] for p in points),201),[p[metric] for p in points]])
            for group,rows in groups.items():
                color,marker=STYLES[group];values=one_dimensional(rows,metric,grid,inverse)
                ax.plot(grid*100 if inverse else grid*scale,np.array(values)*scale if inverse else np.array(values)*100,
                    color=color,lw=2.5 if group=='Batch VoC' else (1.8 if group=='All baselines' else 1.1),
                    ls='--' if group=='All baselines' else '-',zorder=5 if group=='Batch VoC' else 2)
                if marker:
                    ax.scatter([p['accuracy']*100 if inverse else p[metric]*scale for p in rows],
                               [p[metric]*scale if inverse else p['accuracy']*100 for p in rows],
                               color=color,marker=marker,s=85 if group=='Batch VoC' else 33,edgecolors='white',linewidths=.6,zorder=6 if group=='Batch VoC' else 3)
                curves.append({'view':stem,'metric':metric,'group':group,'grid':grid.tolist(),'values':finite_list(values)})
            if inverse:
                ax.set_xlabel('Required answer accuracy (%)');ax.set_ylabel(label)
                ax.set_xlim(100*grid.min()-1.2,100*grid.max()+1.2);resource_axis(ax,[p[metric]*scale for p in points],'y')
            else:
                ax.set_xlabel(label+' budget');ax.set_ylabel('Best attainable accuracy (%)')
                resource_axis(ax,[p[metric]*scale for p in points],'x')
                ax.set_ylim(max(0,min(p['accuracy'] for p in points)*100-2.5),min(101.2,max(p['accuracy'] for p in points)*100+3))
        legend(fig,groups)
        footers(fig,'Markers are measured policies. Curves are empirical expected-mixture frontiers; every baseline and infeasible region is retained.',
                 'Matched-frontier comparisons are exploratory. Paired eight-question-block uncertainty and reachability are in analysis.json.')
        save(fig,output/stem)
    return curves


def surface(rows,cost_grid,latency_grid):
    """Value-only exact LP; no lexicographic location needed for contours."""
    accuracy=np.array([p['accuracy'] for p in rows]);cost=np.array([p['gpu_usd_per_query'] for p in rows]);latency=np.array([p['request_latency_mean_seconds'] for p in rows])
    cscale=cost.max();lscale=latency.max();constraints=np.array([cost/cscale,latency/lscale])
    z=np.full((len(latency_grid),len(cost_grid)),np.nan)
    for j,l in enumerate(latency_grid):
        for i,c in enumerate(cost_grid):
            solved=linprog(-accuracy,A_ub=constraints,b_ub=[c/cscale,l/lscale],A_eq=np.ones((1,len(rows))),b_eq=[1.],bounds=(0,None),method='highs')
            if solved.status==2:continue
            require(solved.success,'Joint envelope optimization failed')
            require(cost@solved.x<=c+1e-7*cscale and latency@solved.x<=l+1e-7*lscale,'LP exceeded resources')
            z[j,i]=accuracy@solved.x
    return z


def linked_budget_path(rows,multipliers,reference):
    """Sample-optimal expected mixtures as BOTH reference caps scale together.

    Accuracy is maximized first. A second LP minimizes normalized resources on
    that accuracy face, so plateau optima need not spend the whole allowance.
    This is a conditional empirical reference, not a new measured controller.
    """
    accuracy=np.array([p['accuracy'] for p in rows]);cost=np.array([p['gpu_usd_per_query'] for p in rows])
    latency=np.array([p['request_latency_mean_seconds'] for p in rows]);cs=cost.max();ls=latency.max()
    constraints=np.array([cost/cs,latency/ls]);result=[]
    for factor in multipliers:
        caps=np.array([reference['gpu_usd_per_query']*factor,reference['request_latency_mean_seconds']*factor])
        bound=caps/[cs,ls]
        first=linprog(-accuracy,A_ub=constraints,b_ub=bound,A_eq=np.ones((1,len(rows))),b_eq=[1.],bounds=(0,None),method='highs')
        point={'budget_multiplier':float(factor),'cost_cap':float(caps[0]),'latency_cap':float(caps[1])}
        if first.status==2:
            result.append({**point,'feasible':False});continue
        require(first.success,'Linked-cap accuracy optimization failed');best=float(accuracy@first.x)
        second=linprog(cost/cs+latency/ls,A_ub=np.r_[constraints,[-accuracy]],b_ub=np.r_[bound,-best+1e-10],
            A_eq=np.ones((1,len(rows))),b_eq=[1.],bounds=(0,None),method='highs')
        require(second.success,'Linked-cap resource tie break failed');w=second.x
        c,t,a=float(cost@w),float(latency@w),float(accuracy@w)
        require(c<=caps[0]+1e-7*cs and t<=caps[1]+1e-7*ls and a>=best-2e-7,'Conditional optimum violates its bounds')
        result.append({**point,'feasible':True,'gpu_usd_per_query':c,'request_latency_mean_seconds':t,'accuracy':a,
            'weights':{p['configuration_id']:float(v) for p,v in zip(rows,w) if v>1e-12}})
    return result


def joint_figure(data,points,groups,output):
    costs=np.unique(np.r_[np.geomspace(min(p['gpu_usd_per_query'] for p in points),max(p['gpu_usd_per_query'] for p in points),55),[p['gpu_usd_per_query'] for p in points]])
    latencies=np.unique(np.r_[np.geomspace(min(p['request_latency_mean_seconds'] for p in points),max(p['request_latency_mean_seconds'] for p in points),55),[p['request_latency_mean_seconds'] for p in points]])
    baseline=surface(groups['All baselines'],costs,latencies);print('BASELINE_SURFACE_COMPLETE',flush=True)
    ours=surface(groups['Batch VoC'],costs,latencies);print('VOC_SURFACE_COMPLETE',flush=True)
    reference=next(p for p in points if p['configuration_id']=='Qwen/Qwen3-0.6B::Fixed_512_batch_8')
    needed=[max(p['gpu_usd_per_query']/reference['gpu_usd_per_query'],
                p['request_latency_mean_seconds']/reference['request_latency_mean_seconds']) for p in points]
    factors=np.unique(np.r_[np.geomspace(.5*min(needed),1.05*max(needed),90),1.])
    paths={name:linked_budget_path(groups[name],factors,reference) for name in ('All baselines','Batch VoC')}
    delta=100*(ours-baseline);xx,yy=np.meshgrid(costs*1000,latencies)
    fig,axes=plt.subplots(1,3,figsize=(17.6,8.2),sharex=True,sharey=True)
    fig.subplots_adjust(left=.065,right=.97,top=.74,bottom=.34,wspace=.38);banner(fig,'03  |  Money and waiting time define the attainable region',data)
    low=np.floor(100*min(p['accuracy'] for p in points)/5)*5;high=min(100,np.ceil(100*max(p['accuracy'] for p in points)/5)*5)
    if high<=low:high=low+5
    for ax,z,title in zip(axes[:2],(100*baseline,100*ours),('A   All measured baselines','B   Batch-aware VoC')):
        filled=ax.contourf(xx,yy,np.ma.masked_invalid(z),levels=np.linspace(low,high,21),cmap='Blues',vmin=low,vmax=high)
        if np.isfinite(z).any() and np.nanmax(z)>np.nanmin(z)+.2:
            lines=ax.contour(xx,yy,np.ma.masked_invalid(z),levels=np.linspace(np.nanmin(z),np.nanmax(z),11)[1:-1],colors='#285c88',linewidths=.65)
            ax.clabel(lines,fmt=lambda v:f'{v:.1f}%',fontsize=7,inline=True)
        ax.set_title(title,loc='left',fontsize=11,pad=15)
    cb=fig.colorbar(filled,ax=axes[:2],fraction=.025,pad=.025,shrink=.95);cb.set_label('Expected-mix sample accuracy (%)')
    finite=delta[np.isfinite(delta)];limit=max(1.,float(abs(finite).max())) if finite.size else 1.
    gap=axes[2].pcolormesh(xx,yy,np.ma.masked_invalid(delta),cmap='RdBu',norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit),shading='nearest')
    cb=fig.colorbar(gap,ax=axes[2],fraction=.046,pad=.04);cb.set_label('VoC − baseline accuracy (pp)')
    axes[2].set_title('C   Advantage under both same caps',loc='left',fontsize=11,pad=15)
    for index,(name,color,ls) in enumerate((('All baselines',INK,'--'),('Batch VoC','#ce3c48','-'))):
        path=[p for p in paths[name] if p['feasible']]
        for ax in (axes[index],axes[2]):
            ax.plot([p['gpu_usd_per_query']*1000 for p in path],[p['request_latency_mean_seconds'] for p in path],
                color=color,lw=2.2,ls=ls,zorder=7)
    for ax in axes:
        for name,rows in groups.items():
            if name=='All baselines':continue
            color,marker=STYLES[name]
            ax.scatter([p['gpu_usd_per_query']*1000 for p in rows],[p['request_latency_mean_seconds'] for p in rows],
                marker=marker,s=58 if name=='Batch VoC' else 24,facecolors='#ce3c48' if name=='Batch VoC' else 'white',
                edgecolors='#ce3c48' if name=='Batch VoC' else color,linewidths=.7,zorder=5)
        ax.set_facecolor('#eff2f7');ax.set_xlabel('GPU cost cap (USD / 1,000 questions)')
        resource_axis(ax,(costs*1000).tolist(),'x');resource_axis(ax,latencies.tolist(),'y')
    axes[0].set_ylabel('Mean response time cap (seconds)')
    legend(fig,[g for g in groups if g!='All baselines'],y=.17,ncol=4,candidate_color='#ce3c48',extra_handles=(
        Line2D([],[],color=INK,lw=2,ls='--',label='Baseline linked-cap optimum'),
        Line2D([],[],color='#ce3c48',lw=2,label='VoC linked-cap optimum')))
    fig.text(.065,.115,'Blue lines: equal attainable sample accuracy. Stars: actual VoC measurements. Gray: infeasible; the accuracy gap may favor either method.',fontsize=8.5,color=MUTED)
    fig.text(.065,.078,'Paths maximize sample accuracy as both caps scale relative to Fixed512/batch8; resource ties are minimized. They are conditional expected mixtures.',fontsize=8.5,color=MUTED)
    fig.text(.065,.041,'Contours and paths use measured policies, not a preference loss or extra observations. Warm-policy mixtures are exploratory; setup/idle are accounted separately.',fontsize=8.5,color=MUTED)
    save(fig,output/'experiment-3-joint-resources')
    return {'cost_caps':costs.tolist(),'latency_caps':latencies.tolist(),
        'baseline_accuracy':[[None if not np.isfinite(v) else float(v) for v in row] for row in baseline],
        'voc_accuracy':[[None if not np.isfinite(v) else float(v) for v in row] for row in ours],
        'linked_budget_paths':paths,'linked_budget_reference':reference['configuration_id'],
        'path_scope':'Conditional sample-optimal expected mixtures under linked cost/time caps; not additional observations or a proof of population superiority.'}


def measured_figure(data,points,groups,output):
    fig,axes=plt.subplots(1,3,figsize=(16.6,7.3));fig.subplots_adjust(left=.065,right=.97,top=.74,bottom=.27,wspace=.28)
    banner(fig,'Every configuration, without smoothing',data)
    for ax,metric,label,scale in zip(axes,('full_generated_tokens',*METRICS),('Generated tokens / question',*[v[0] for v in METRICS.values()]),(1,1000,1)):
        style(ax)
        for name,rows in groups.items():
            if name=='All baselines':continue
            color,marker=STYLES[name]
            ax.scatter([p[metric]*scale for p in rows],[p['accuracy']*100 for p in rows],color=color,marker=marker,
                s=85 if name=='Batch VoC' else 35,edgecolors='white',linewidths=.6,zorder=5 if name=='Batch VoC' else 2)
        ax.set_xlabel(label);ax.set_ylabel('Answer accuracy (%)')
        if metric!='full_generated_tokens':resource_axis(ax,[p[metric]*scale for p in points],'x')
        ax.set_ylim(max(0,min(p['accuracy'] for p in points)*100-3),min(101.2,max(p['accuracy'] for p in points)*100+3))
    legend(fig,[g for g in groups if g!='All baselines'])
    footers(fig,'Every marker is an actual configuration on the same questions. Coincident measurements remain coincident; no jitter or invented observations.',
             'One measured serving repeat. Fifty-nine configurations include batch 1/4 fixed anchors and the denser batch 8 policy grid.')
    save(fig,output/'all-measured-configurations')


def fitted_figure(data,points,output):
    fig,axes=plt.subplots(2,2,figsize=(14.2,10.7));fig.subplots_adjust(left=.075,right=.96,top=.81,bottom=.16,wspace=.24,hspace=.49)
    banner(fig,'Controlled slices: how much curvature does the data support?',data)
    by_id={p['configuration_id']:p for p in points}
    for row,(name,metrics) in zip(axes,data['fits'].items()):
        color=MUTED if name.startswith('Fixed') else BLUE
        for ax,(metric,fit) in zip(row,metrics.items()):
            style(ax);label,scale=METRICS[metric];grid=np.array(fit['grid'])*scale
            lo=[];hi=[]
            for band in fit['uncertainty']:
                value=band['conditional_percentile_band']
                lo.append(np.nan if value is None else value[0]*100);hi.append(np.nan if value is None else value[1]*100)
            ax.fill_between(grid,lo,hi,color=color,alpha=.13,linewidth=0)
            ax.plot(grid,np.array(fit['fitted_accuracy'])*100,color=color,lw=2)
            rows=[by_id[i] for i in fit['configuration_ids']]
            ax.scatter([p[metric]*scale for p in rows],[p['accuracy']*100 for p in rows],color=color,s=45,edgecolors='white',linewidths=.7,zorder=4)
            ax.set_title(name,loc='left',fontsize=11,pad=28);ax.set_xlabel(label);ax.set_ylabel('Answer accuracy (%)')
            ratio=fit['selected']['leave_configuration_out_mse']/max(fit['constant_leave_configuration_out_mse'],1e-12)
            ax.text(0,1.025,f"{len(rows)} actual points · leave-point-out MSE / constant = {ratio:.2f}",transform=ax.transAxes,fontsize=8.5,color=MUTED)
            resource_axis(ax,[p[metric]*scale for p in rows],'x');ax.set_ylim(max(0,min(p['accuracy'] for p in points)*100-8),min(101.2,max(p['accuracy'] for p in points)*100+6))
    footers(fig,'Dots are actual observations; smooth lines are bounded quadratic-log fits, selected within each controlled slice. No extrapolation or required U-shape.',
             'Shading: exploratory paired-block percentile bands within each draw’s measured range. Fitted values are never used to calculate reported advantages.',y=.07)
    save(fig,output/'controlled-slice-fits')


def render(analysis_path,output):
    analysis_path,output=Path(analysis_path),Path(output);data=json.loads(analysis_path.read_text())
    require(data['status']=='complete' and not data['fitted_values_used_for_advantage_metrics'],'Require audited comparisons')
    points=data['points'];by_id={p['configuration_id']:p for p in points};groups={g:[by_id[i] for i in indices] for g,indices in data['groups'].items()}
    require(len(points)==59 and len(by_id)==59,'Require every registered measured configuration')
    output.mkdir(parents=True,exist_ok=False);configure()
    measured_figure(data,points,groups,output)
    curves=one_dimensional_figures(data,points,groups,output)
    joint=joint_figure(data,points,groups,output)
    fitted_figure(data,points,output)
    with (output/'measurements.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(points[0]),lineterminator='\n');writer.writeheader();writer.writerows(points)
    proof={'source_analysis_sha256':digest(analysis_path),'source_sha256':digest(__file__),'curves':curves,'joint_surface':joint,
        'measurements':59,'new_observations_invented':False,'fitted_superiority_or_shape_assumed':False,
        'figures':{p.name:digest(p) for p in sorted(output.glob('*'))}}
    (output/'FIGURE_PROVENANCE.json').write_text(json.dumps(proof,indent=2,allow_nan=False)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis',required=True);parser.add_argument('--output',required=True);args=parser.parse_args()
    render(args.analysis,args.output)


if __name__=='__main__':
    main()
