"""Exact measured-policy frontiers under two caps, with signed control gaps."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from scripts.audit_compare_study import digest,require
from scripts.plot_joint_v2 import surface,linked_budget_path
from scripts.plot_dense_stop import INK,MUTED,style,save


def plot(analysis,output):
    analysis,output=Path(analysis),Path(output);a=json.loads(analysis.read_text())
    require(a['status']=='complete' and not a['observations_added'],'Require audited complete raw-mean analysis')
    output.mkdir(parents=True,exist_ok=False);byid={r['configuration_id']:r for r in a['points']}
    candidates=a['groups']['Token VoC']+a['groups']['Joint VoC'];controls=a['groups']['All baselines']
    require(set(candidates).isdisjoint(controls) and set(candidates+controls)==set(byid),'Keep the complete comparison family')
    summaries={};reference=byid[a['primary_direct_contrast']['baseline']]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':INK,'axes.labelcolor':INK,'figure.facecolor':'white'})
    for metric,scale,label,stem in [('full_generated_tokens',1.,'Full generated token cap / question','06-joint-token-time'),
        ('gpu_usd_per_query',1000.,'GPU cost cap (USD / 1,000 questions)','07-joint-gpu-time')]:
        # Existing exact LP helpers use a generic positive resource in the
        # gpu_usd_per_query slot. The outward metadata keeps the real units.
        mapped={k:{**v,'gpu_usd_per_query':v[metric]} for k,v in byid.items()}
        groups={'All baselines':[mapped[k] for k in controls],'VoC':[mapped[k] for k in candidates]}
        xs=np.unique(np.r_[np.geomspace(min(r[metric] for r in byid.values()),max(r[metric] for r in byid.values()),40),[r[metric] for r in byid.values()]])
        ys=np.unique(np.r_[np.geomspace(min(r['request_latency_mean_seconds'] for r in byid.values()),max(r['request_latency_mean_seconds'] for r in byid.values()),40),[r['request_latency_mean_seconds'] for r in byid.values()]])
        base=surface(groups['All baselines'],xs,ys);ours=surface(groups['VoC'],xs,ys);delta=100*(ours-base)
        for z,name in ((base,'All baselines'),(ours,'VoC')):
            finite=np.isfinite(z)
            require(not (finite[:,:-1]&~finite[:,1:]).any() and not (finite[:-1,:]&~finite[1:,:]).any(),
                'Increasing a resource cap cannot make a measured-policy mixture infeasible')
            for axis in (0,1):
                differences=np.diff(z,axis=axis)
                require((differences[np.isfinite(differences)]>=-1e-7).all(),
                    'Attainable accuracy must be monotone in either resource cap')
            require(np.nanmax(z)<=max(p['accuracy'] for p in groups[name])+1e-7,'LP exceeds the measured family maximum')
        ref=mapped[reference['configuration_id']]
        needed=[max(r['gpu_usd_per_query']/ref['gpu_usd_per_query'],r['request_latency_mean_seconds']/ref['request_latency_mean_seconds']) for r in mapped.values()]
        factors=np.unique(np.r_[np.geomspace(.7*min(needed),1.02*max(needed),70),1.])
        paths={k:linked_budget_path(v,factors,ref) for k,v in groups.items()}
        # Main table caps are grid vertices, so exact LP grids must agree.
        table_checks=[]
        for r in a['joint_budget']:
            if r['metrics']!=[metric,'request_latency_mean_seconds']:continue
            ix=np.flatnonzero(np.isclose(xs,r['resource_caps'][0],rtol=0,atol=1e-12));iy=np.flatnonzero(np.isclose(ys,r['resource_caps'][1],rtol=0,atol=1e-12))
            require(len(ix)==len(iy)==1,'A registered table cap is missing from the surface')
            for value,key in ((ours[iy[0],ix[0]],'voc_accuracy'),(base[iy[0],ix[0]],'baseline_accuracy')):
                require(not np.isfinite(value) if r[key] is None else abs(value-r[key])<1e-8,'Surface and three-experiment table disagree')
            table_checks.append(r['cap_reference'])
        fig,axes=plt.subplots(1,3,figsize=(17.8,7.7),sharex=True,sharey=True)
        fig.subplots_adjust(top=.74,bottom=.27,left=.065,right=.965,wspace=.36)
        fig.text(.065,.955,'EXPERIMENT 03 / TWO RESOURCE CONSTRAINTS',fontsize=10,color='#365bff',weight='bold')
        fig.text(.065,.895,'Accuracy when both resource caps must hold',fontsize=25,weight='bold')
        fig.text(.065,.84,f"{a['questions']} fresh questions | {len(candidates)} VoC candidates vs all{len(controls)} controls | {len(byid)} actual policy measurements",fontsize=10,color=MUTED)
        xx,yy=np.meshgrid(xs*scale,ys);low=100*min(r['accuracy'] for r in byid.values());high=100*max(r['accuracy'] for r in byid.values())
        if high-low<1e-8:high=low+1
        for ax,z,title in zip(axes[:2],(100*base,100*ours),('A | Complete baseline frontier','B | Registered VoC policy family')):
            filled=ax.contourf(xx,yy,np.ma.masked_invalid(z),levels=np.linspace(low,high,30),cmap='Blues',vmin=low,vmax=high,extend='both')
            if np.isfinite(z).any() and np.nanmax(z)-np.nanmin(z)>.1:
                lines=ax.contour(xx,yy,np.ma.masked_invalid(z),levels=np.linspace(np.nanmin(z),np.nanmax(z),11)[1:-1],colors='#356a98',linewidths=.65)
                ax.clabel(lines,levels=lines.levels[::3],fmt=lambda v:f'{v:.1f}%',fontsize=7,inline=True)
            ax.set_title(title,loc='left',fontsize=11,pad=13)
        cb=fig.colorbar(filled,ax=axes[:2],fraction=.025,pad=.025);cb.set_label('Attainable sample accuracy (%)',fontsize=9)
        finite=delta[np.isfinite(delta)];limit=max(1.,float(abs(finite).max())) if len(finite) else 1.
        gap=axes[2].pcolormesh(xx,yy,np.ma.masked_invalid(delta),cmap='RdBu',norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit),shading='nearest')
        cb=fig.colorbar(gap,ax=axes[2],fraction=.045,pad=.035);cb.set_label('VoC minus baseline (pp)',fontsize=9)
        axes[2].set_title('C | Signed accuracy difference',loc='left',fontsize=11,pad=13)
        for k,rows in groups.items():
            color='#cb3f50' if k=='VoC' else '#7b8a9d';marker='D' if k=='VoC' else 'o'
            for ax in axes:
                ax.scatter([r['gpu_usd_per_query']*scale for r in rows],[r['request_latency_mean_seconds'] for r in rows],
                    marker=marker,s=43 if k=='VoC' else 22,color=color,edgecolors='white',linewidths=.6,zorder=6)
            path=[r for r in paths[k] if r['feasible']]
            for ax in (axes[0 if k=='All baselines' else 1],axes[2]):
                ax.plot([r['gpu_usd_per_query']*scale for r in path],[r['request_latency_mean_seconds'] for r in path],
                    color=color,lw=2,ls='--' if k=='All baselines' else '-',zorder=7)
        for ax in axes:
            style(ax);ax.set_facecolor('#edf2f7');ax.set_xlabel(label);ax.set_xlim(xs[0]*scale,xs[-1]*scale);ax.set_ylim(ys[0],ys[-1])
        axes[0].set_ylabel('Mean response-time cap (seconds)')
        handles=[Line2D([],[],marker='o',color='#7b8a9d',ls='none',label='All measured controls'),
            Line2D([],[],marker='D',color='#cb3f50',ls='none',label='All measured VoC candidates'),
            Line2D([],[],color='#7b8a9d',ls='--',label='Baseline linked-cap optimum'),
            Line2D([],[],color='#cb3f50',label='VoC linked-cap optimum')]
        fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.51,.155),ncol=4,frameon=False,fontsize=9)
        fig.text(.065,.105,'Blue contours: equal attainable accuracy from measured-policy whole-batch mixtures. Gray: infeasible. The right panel may favor either family.',fontsize=8.5,color=MUTED)
        fig.text(.065,.065,'Paths scale both Fixed512 reference caps together, maximize sample accuracy and then minimize resources on ties. No fitted response values enter.',fontsize=8.5,color=MUTED)
        fig.text(.065,.025,'This grid adds zero observations and has no cell-wise significance claim. Paired uncertainty and unreachable resamples remain in the tables.',fontsize=8.5,color=MUTED)
        save(fig,output/stem)
        finite_list=lambda z:[[None if not np.isfinite(v) else float(v) for v in row] for row in z]
        summaries[metric]=dict(x_metric=metric,x_caps=xs.tolist(),mean_latency_caps=ys.tolist(),baseline_accuracy=finite_list(base),voc_accuracy=finite_list(ours),
            signed_gap_pp=finite_list(delta),linked_paths=paths,path_x_slot_maps_to_metric=metric,main_table_caps_checked=table_checks,
            grid_is_new_observations=False,pointwise_significance_claim=False,stem=stem)
        print(json.dumps(dict(joint_surface_complete=metric,shape=list(delta.shape),table_caps_checked=len(table_checks))),flush=True)
    (output/'SURFACES.json').write_text(json.dumps(dict(status='complete',source_analysis_sha256=digest(analysis),source_sha256=digest(__file__),surfaces=summaries,
        candidates=candidates,controls=controls,resource_feasibility_and_accuracy_monotonicity_checked=True,
        rendering_covers_floating_point_roundoff_at_color_limits=True,
        scope='Exact LP expected mixtures of complete measured batch policies, with both constraints enforced. Fixed candidate sets; no new measurements, outcome-based point deletion or universal superiority claim.'),indent=2,allow_nan=False)+'\n')
    (output/'FIGURE_PROVENANCE.json').write_text(json.dumps(dict(source_analysis_sha256=digest(analysis),source_sha256=digest(__file__),
        observations_added=False,files={p.name:digest(p) for p in output.iterdir() if p.is_file()}),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--analysis',required=True);p.add_argument('--output',required=True);a=p.parse_args();plot(a.analysis,a.output)
