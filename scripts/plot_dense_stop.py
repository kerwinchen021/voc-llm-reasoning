"""Show every measured setting, empirical tradeoffs and supported cost contours."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter
from scripts.audit_compare_study import digest,require
from scripts.analyze_joint_v2 import one_dimensional
from scripts.measured_cost_surface import vertices,geometry,interpolate,diagnostic
from scripts.plot_advantage_tokens import frontier

INK='#172b43';MUTED='#6e8095';RED='#cb3f50'
STYLES={'Fixed budgets':('#78889a','o'),'Matched confidence':('#ad842b','v'),
    'Mean gain control':('#9b69b3','X'),'Previous Advantage':('#d69343','P'),
    'Previous Dense Stop':('#d69343','P'),
    'Accuracy only':('#c36e8e','x'),'Token VoC':('#365bff','*'),'Joint VoC':('#008f91','D'),
    'Confidence stopping':('#ad842b','v'),'Matched confidence stopping':('#9b69b3','^'),
    'Fixed verify/restart':('#d69343','D'),'Action ablations':('#c36e8e','x'),
    'Previous RiskVoC':('#008f91','P'),'Advantage VoC':('#365bff','*')}
LABELS={'full_generated_tokens':('Full generated tokens / question',1.),
    'gpu_usd_per_query':('GPU USD / 1,000 questions',1000.),
    'request_latency_mean_seconds':('Mean response time (seconds)',1.)}


def style(ax):
    ax.spines[['top','right']].set_visible(False)
    for k in ('left','bottom'):ax.spines[k].set_color('#d4dfeb')
    ax.grid(color='#e1e8f0',lw=.7,alpha=.8);ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED,labelsize=9)


def save(fig,path):
    fig.savefig(path.with_suffix('.png'),dpi=280,bbox_inches='tight',pad_inches=.18)
    fig.savefig(path.with_suffix('.svg'),bbox_inches='tight',pad_inches=.18)
    plt.close(fig)


def plot(analysis_path,output):
    analysis_path,output=Path(analysis_path),Path(output);data=json.loads(analysis_path.read_text())
    require(data['status']=='complete' and not data['observations_added'],'Require completed measured analysis')
    output.mkdir(parents=True,exist_ok=False);points=data['points'];byid={r['configuration_id']:r for r in points}
    groups={k:[byid[x] for x in ids] for k,ids in data['groups'].items()}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':INK,'axes.labelcolor':INK,'figure.facecolor':'white','savefig.facecolor':'white'})
    cohort=data.get('cohort_label',f"{data['questions']} fresh official-test questions")
    subtitle=f"{cohort} | {len(points)} measured configurations | frozen Qwen3-0.6B / NVIDIA L4"
    sweeps=[k for k in ('All baselines','Token VoC','Joint VoC','Advantage VoC') if k in groups]
    for inverse,stem,title in [(True,'01-equal-accuracy','01 | Resources needed for the same accuracy'),(False,'02-equal-resources','02 | Accuracy at the same resource budget')]:
        fig,axes=plt.subplots(1,3,figsize=(16.4,6.7));fig.subplots_adjust(top=.74,bottom=.24,left=.065,right=.98,wspace=.30)
        fig.text(.065,.94,title,fontsize=21,weight='bold');fig.text(.065,.885,subtitle,fontsize=10,color=MUTED)
        for ax,(metric,(label,scale)) in zip(axes,LABELS.items()):
            style(ax)
            grid=np.linspace(min(p['accuracy'] for p in points),max(p['accuracy'] for p in points),180) if inverse else np.linspace(min(p[metric] for p in points),max(p[metric] for p in points),180)
            for name in sweeps:
                rows=groups[name];color,marker=('#78889a','o') if name=='All baselines' else STYLES[name]
                vals=np.array(one_dimensional(rows,metric,grid,inverse))
                ax.plot(grid*100 if inverse else grid*scale,vals*scale if inverse else vals*100,color=color,lw=2.1,label=name)
                ax.scatter([p['accuracy']*100 if inverse else p[metric]*scale for p in rows],
                    [p[metric]*scale if inverse else p['accuracy']*100 for p in rows],c=color,marker=marker,s=40,edgecolors='white',linewidths=.45,zorder=4)
            ax.set_xlabel('Required accuracy (%)' if inverse else label+' budget')
            ax.set_ylabel(label if inverse else 'Best attainable accuracy (%)')
        handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.52,.105),ncol=3,frameon=False)
        fig.text(.065,.06,'Dots are real measurements. Lines are input-independent whole-batch mixture frontiers; they add no observations.',fontsize=8.5,color=MUTED)
        fig.text(.065,.025,'All controls remain. Matched sample accuracy is not a population-equivalence claim; paired uncertainty is in the tables.',fontsize=8.5,color=MUTED)
        save(fig,output/stem)
    v=vertices(points);tri,lo,scale=geometry(v);gx=np.linspace(v[:,0].min(),v[:,0].max(),360);gy=np.linspace(v[:,1].min(),v[:,1].max(),260)
    xx,yy=np.meshgrid(gx,gy);zz,_=interpolate(v,np.c_[xx.ravel(),yy.ravel()]);zz=zz.reshape(xx.shape)
    fig,ax=plt.subplots(figsize=(12.8,8.5));fig.subplots_adjust(top=.77,bottom=.26,left=.085,right=.90)
    fig.text(.085,.955,'VALUE OF COMPUTATION / MEASURED RESOURCE FRONTIER',color='#365bff',fontsize=10,weight='bold')
    fig.text(.085,.895,'03 | Measured-cost interpolation',fontsize=26,weight='bold')
    fig.text(.085,.845,'Inside observed support only  |  '+subtitle,fontsize=9.5,color=MUTED)
    style(ax);ax.set_facecolor('#eef2f7')
    low,high=v[:,2].min(),v[:,2].max()
    if high-low<1e-12:low,high=max(0.,low-.01),high+.01
    levels=np.linspace(low,high,30)
    filled=ax.contourf(xx,yy*100,np.ma.masked_invalid(zz),levels=levels,cmap='Blues',alpha=.83,zorder=0)
    cs=ax.contour(xx,yy*100,np.ma.masked_invalid(zz),levels=np.linspace(low,high,17)[1:-1],colors='#356a98',linewidths=.65,zorder=1)
    ax.clabel(cs,levels=cs.levels[::3],fmt=lambda x:f'${x:.2f}',fontsize=7.5,inline=True)
    for name,rows in groups.items():
        if name=='All baselines':continue
        color,marker=STYLES[name]
        kw={} if marker=='x' else {'edgecolors':'white','linewidths':.7}
        ax.scatter([r['full_generated_tokens'] for r in rows],[100*r['accuracy'] for r in rows],color=color,marker=marker,
            s=90 if 'VoC' in name else 42,zorder=5,**kw)
    hull=frontier(points);ax.plot([r['full_generated_tokens'] for r in hull],[100*r['accuracy'] for r in hull],color=RED,lw=2.5,zorder=6)
    primary=byid[data['primary_direct_contrast']['candidate']]
    ax.scatter(primary['full_generated_tokens'],100*primary['accuracy'],s=155,marker='o',facecolors='none',edgecolors=INK,linewidths=1.2,zorder=7)
    baseline=byid[data['primary_direct_contrast']['baseline']]
    ax.scatter(baseline['full_generated_tokens'],100*baseline['accuracy'],s=115,marker='s',facecolors='none',edgecolors=INK,linewidths=1.1,zorder=7)
    for point,label,offset in ((primary,'Registered VoC primary',(10,-25)),(baseline,'Fixed512 reference',(10,16))):
        ax.annotate(label,(point['full_generated_tokens'],100*point['accuracy']),xytext=offset,textcoords='offset points',
            fontsize=8,color=INK,ha='left',va='center',zorder=8,
            bbox=dict(boxstyle='round,pad=.25',fc='white',ec='#d4dfeb',alpha=.92,lw=.6),
            arrowprops=dict(arrowstyle='-',color=INK,lw=.7))
    # Leave visible room around boundary measurements; the unsupported padding
    # stays gray rather than extending the interpolation beyond its hull.
    xpad=max(15.,.025*np.ptp(v[:,0]));ypad=max(.65,2.5*np.ptp(v[:,1]))
    ax.set_xlim(v[:,0].min()-xpad,v[:,0].max()+xpad)
    ax.set_ylim(100*v[:,1].min()-ypad,100*v[:,1].max()+ypad)
    ax.set_xlabel('Full generated tokens / question',labelpad=10);ax.set_ylabel('Answer accuracy (%)',labelpad=10)
    cb=fig.colorbar(filled,ax=ax,fraction=.035,pad=.028);cb.set_label('Measured GPU USD / 1,000 questions',fontsize=9)
    cb.formatter=StrMethodFormatter('${x:.2f}');cb.update_ticks();cb.ax.tick_params(labelsize=8,colors=MUTED)
    handles=[Line2D([],[],color=color,marker=marker,ls='none',markersize=7,label=name) for name,(color,marker) in STYLES.items() if name in groups]
    handles += [Line2D([],[],color=RED,lw=2,label='Best sample token-accuracy frontier (all policies)'),
        Line2D([],[],color=INK,marker='o',markerfacecolor='none',ls='none',label='Registered primary'),
        Line2D([],[],color=INK,marker='s',markerfacecolor='none',ls='none',label='Fixed512 reference')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.51,.12),ncol=3,frameon=False,fontsize=8.5)
    fig.text(.085,.077,'Blue lines interpolate measured costs; gray is outside support. Coincident coordinates use the cheapest observation for the surface only.',fontsize=8,color=MUTED)
    fig.text(.085,.046,'Red segments are expected mixtures, including baselines. One backbone and a sparse outcome plane do not identify a universal cost law.',fontsize=8,color=MUTED)
    fig.text(.085,.015,f"Actual observations: {len(points)} configurations; interpolation grid: 360 x 260. The grid adds zero experimental observations.",fontsize=8,color=MUTED)
    save(fig,output/'03-measured-cost-support')
    details=diagnostic(points);(output/'INTERPOLATION_DIAGNOSTICS.json').write_text(json.dumps(details,indent=2,allow_nan=False)+'\n')
    provenance=dict(source_analysis_sha256=digest(analysis_path),source_sha256=digest(__file__),
        interpolation_source_sha256=digest('scripts/measured_cost_surface.py'),actual_measurements=len(points),questions=data['questions'],
        observations_added=False,geometry_normalized_by_observed_ranges=True,
        files={p.name:digest(p) for p in output.iterdir() if p.is_file()})
    (output/'FIGURE_PROVENANCE.json').write_text(json.dumps(provenance,indent=2)+'\n');return provenance


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('analysis','output'):p.add_argument('--'+k,required=True)
    a=p.parse_args();print(json.dumps(plot(a.analysis,a.output)))
