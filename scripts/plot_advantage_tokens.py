"""Three token-focused controlled experiments from audited measured policies."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter
from scripts.plot_joint_v2 import banner,legend,footers,STYLES,CANDIDATE_LABELS,one_dimensional
from scripts.plot_budget_trial import configure,style,save,INK,MUTED,BLUE
from scripts.plot_resource_comparisons import resource_axis
from scripts.audit_compare_study import digest,require

METRICS={'full_generated_tokens':('Full generated tokens / question',1.),'gpu_usd_per_query':('GPU cost (USD / 1,000 questions)',1000.),'request_latency_mean_seconds':('Mean response time (seconds)',1.)}

def frontier(rows):
    ordered=sorted(rows,key=lambda r:(r['full_generated_tokens'],-r['accuracy']))
    increasing=[]
    for r in ordered:
        if increasing and r['accuracy']<=increasing[-1]['accuracy']+1e-12:continue
        increasing.append(r)
    hull=[]
    for r in increasing:
        while len(hull)>=2:
            a,b=hull[-2:];s1=(b['accuracy']-a['accuracy'])/(b['full_generated_tokens']-a['full_generated_tokens']);s2=(r['accuracy']-b['accuracy'])/(r['full_generated_tokens']-b['full_generated_tokens'])
            if s1>=s2-1e-12:break
            hull.pop()
        hull.append(r)
    return hull


def render(analysis_path,token_path,output):
    data=json.loads(Path(analysis_path).read_text());token=json.loads(Path(token_path).read_text());output=Path(output)
    require(token['status']=='complete' and token['source_analysis_sha256']==digest(analysis_path),'Token report provenance differs')
    output.mkdir(parents=True,exist_ok=False);configure();points=data['points'];by_id={p['configuration_id']:p for p in points};groups={g:[by_id[i] for i in ids] for g,ids in data['groups'].items()}
    for inverse,stem,title in ((True,'experiment-1-equal-accuracy-tokens','01  |  The resources needed for the same accuracy'),(False,'experiment-2-equal-token-budget','02  |  The accuracy available under the same resource budget')):
        fig,axes=plt.subplots(1,3,figsize=(18.,7.7));fig.subplots_adjust(left=.065,right=.97,top=.74,bottom=.27,wspace=.31);banner(fig,title,data)
        for ax,(metric,(label,scale)) in zip(axes,METRICS.items()):
            style(ax);grid=np.unique(np.r_[np.linspace(min(p['accuracy'] for p in points),max(p['accuracy'] for p in points),251),[p['accuracy'] for p in points]]) if inverse else np.unique(np.r_[np.linspace(min(p[metric] for p in points),max(p[metric] for p in points),251),[p[metric] for p in points]])
            for name,rows in groups.items():
                color,marker=STYLES[name];values=one_dimensional(rows,metric,grid,inverse)
                ax.plot(grid*100 if inverse else grid*scale,np.array(values)*scale if inverse else np.array(values)*100,color=color,lw=2.6 if name in CANDIDATE_LABELS else 1.7 if name=='All baselines' else 1.,ls='--' if name=='All baselines' else '-',zorder=5 if name in CANDIDATE_LABELS else 2)
                if marker:ax.scatter([p['accuracy']*100 if inverse else p[metric]*scale for p in rows],[p[metric]*scale if inverse else p['accuracy']*100 for p in rows],color=color,marker=marker,s=82 if name in CANDIDATE_LABELS else 32,edgecolors='white',linewidths=.6,zorder=6 if name in CANDIDATE_LABELS else 3)
            if inverse:
                ax.set_xlabel('Required answer accuracy (%)');ax.set_ylabel(label);ax.set_xlim(grid.min()*100-1.2,grid.max()*100+1.2);resource_axis(ax,[p[metric]*scale for p in points],'y')
            else:
                ax.set_xlabel(label+' budget');ax.set_ylabel('Best attainable accuracy (%)');ax.set_ylim(100*min(p['accuracy'] for p in points)-2,100*max(p['accuracy'] for p in points)+2);resource_axis(ax,[p[metric]*scale for p in points],'x')
        legend(fig,groups,y=.11,ncol=3)
        footers(fig,f'Markers: all {len(points)} measured policies. Lines: input-independent expected-mixture frontiers. Tokens include checkpoint, continuation and final answer.',
            'All fourteen controls remain in the baseline envelope. Matched accuracy is a sample target; paired uncertainty and infeasibility are in the CSV tables.',y=.045)
        save(fig,output/stem)
    fig,axes=plt.subplots(1,2,figsize=(16.8,8.4));fig.subplots_adjust(left=.065,right=.95,top=.74,bottom=.28,wspace=.27);banner(fig,'03  |  Token–accuracy relation and measured GPU-cost contours',data)
    hull=frontier(points);red='#ce3c48'
    for ax in axes:
        style(ax)
        for name,rows in groups.items():
            if name=='All baselines':continue
            color,marker=STYLES[name];ax.scatter([p['full_generated_tokens'] for p in rows],[100*p['accuracy'] for p in rows],marker=marker,color=color,s=82 if name=='Advantage VoC' else 40,edgecolors='white',linewidths=.7,zorder=6)
        ax.set_xlabel('Full generated tokens / question');ax.set_ylabel('Answer accuracy (%)');ax.set_ylim(100*min(p['accuracy'] for p in points)-1.8,100*max(p['accuracy'] for p in points)+1.8)
    axes[0].set_title('A   One frozen backbone, two controlled sweeps',loc='left',fontsize=11,pad=18)
    fit_details={}
    for name,fit in token['token_accuracy_fits'].items():
        color=MUTED if name.startswith('Fixed') else BLUE;grid=np.array(fit['grid']);band=np.array([r['conditional_percentile_band'] or [np.nan,np.nan] for r in fit['uncertainty']])*100
        axes[0].plot(grid,np.array(fit['fitted_accuracy'])*100,color=color,lw=2);axes[0].fill_between(grid,band[:,0],band[:,1],color=color,alpha=.11)
        ratio=fit['selected']['leave_configuration_out_mse']/max(fit['constant_leave_configuration_out_mse'],1e-12);fit_details[name]={'leave_point_out_mse_over_constant':ratio}
    # Coincident token/accuracy coordinates can have distinct physical costs.
    # For this explicitly lower-cost interpolant use the cheapest measured one;
    # every original policy remains a separate marker and in the raw tables.
    unique={}
    for p in points:
        key=(p['full_generated_tokens'],p['accuracy'])
        if key not in unique or p['gpu_usd_per_query']<unique[key]['gpu_usd_per_query']:unique[key]=p
    rows=list(unique.values());xx=np.array([p['full_generated_tokens'] for p in rows]);yy=np.array([100*p['accuracy'] for p in rows]);zz=np.array([1000*p['gpu_usd_per_query'] for p in rows])
    tri=mtri.Triangulation(xx,yy);gx=np.linspace(xx.min(),xx.max(),220);gy=np.linspace(yy.min(),yy.max(),180);mx,my=np.meshgrid(gx,gy);surface=mtri.LinearTriInterpolator(tri,zz)(mx,my)
    filled=axes[1].contourf(mx,my,surface,levels=np.linspace(zz.min(),zz.max(),27),cmap='Blues',alpha=.72,zorder=0)
    lines=axes[1].contour(mx,my,surface,levels=np.linspace(zz.min(),zz.max(),15)[1:-1],colors='#295c87',linewidths=.65,zorder=1)
    axes[1].clabel(lines,levels=lines.levels[::3],fmt=lambda v:f'${v:.2f}',fontsize=8,inline=True)
    axes[1].set_title('B   Measured-cost interpolation inside observed support',loc='left',fontsize=11,pad=18);axes[1].set_facecolor('#eff2f7')
    axes[1].plot([p['full_generated_tokens'] for p in hull],[100*p['accuracy'] for p in hull],color=red,lw=2.4,zorder=7)
    cb=fig.colorbar(filled,ax=axes[1],fraction=.04,pad=.03);cb.set_label('GPU USD / 1,000 questions')
    cb.formatter=StrMethodFormatter('${x:.2f}');cb.update_ticks()
    handles=[Line2D([],[],color=STYLES[name][0],marker=STYLES[name][1],ls='none',label=name,markersize=8) for name in groups if name!='All baselines']
    handles.append(Line2D([],[],color=red,lw=2.3,label='Best sample token–accuracy frontier (all policies)'))
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.51,.13),ncol=3,frameon=False,fontsize=9)
    fig.text(.065,.108,'Fits: bounded log-token quadratics with paired-block bands. Fits are descriptive and do not determine reported gains.',fontsize=8.4,color=MUTED)
    fig.text(.065,.082,'Blue contours interpolate measured GPU costs; gray has no support. Coincident coordinates use the cheapest observation for the surface only.',fontsize=8.4,color=MUTED)
    fig.text(.065,.045,'Red segments are expected mixtures of measured policies, including baselines. One backbone and the measured policies do not identify a universal or multi-model scaling law.',fontsize=8.4,color=MUTED)
    save(fig,output/'experiment-3-token-accuracy-contours')
    proof=dict(source_analysis_sha256=digest(analysis_path),source_token_report_sha256=digest(token_path),source_sha256=digest(__file__),actual_measurements=len(points),backbones=1,observations_added=False,contour_method='Piecewise linear interpolation within the measured token/accuracy convex hull; minimum measured GPU cost for coincident coordinates. Not an identified physical law.',global_token_frontier=[dict(configuration_id=p['configuration_id'],tokens=p['full_generated_tokens'],accuracy=p['accuracy']) for p in hull],fit_diagnostics=fit_details,files={p.name:digest(p) for p in sorted(output.iterdir())})
    (output/'TOKEN_FIGURE_PROVENANCE.json').write_text(json.dumps(proof,indent=2,allow_nan=False)+'\n');return proof

if __name__=='__main__':
 p=argparse.ArgumentParser()
 for n in ('analysis','tokens','output'):p.add_argument('--'+n,required=True)
 a=p.parse_args();r=render(a.analysis,a.tokens,a.output);print(json.dumps({'measurements':r['actual_measurements'],'figure_exports':len(r['files'])}))
