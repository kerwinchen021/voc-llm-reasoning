"""Exploratory bounded resource/accuracy curves, separate from raw-mean gains."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.audit_compare_study import digest,require
from scripts.analyze_joint_v2 import fitted_slice
from scripts.plot_dense_stop import INK,MUTED,STYLES,style,save


def fit_curves(analysis_path,output):
    analysis_path,output=Path(analysis_path),Path(output);a=json.loads(analysis_path.read_text())
    require(a['status']=='complete' and not a['observations_added'],'Require measured complete study')
    points=a['points'];ids=[p['configuration_id'] for p in points]
    blocks=np.load(analysis_path.parent/'block-means.npy',allow_pickle=False)
    require(blocks.shape==(a['blocks'],len(points),4),'Unexpected controlled grid')
    rng=np.random.default_rng(20261113)
    resamples=rng.integers(a['blocks'],size=(1000,a['blocks']))
    draws=np.asarray([blocks[s].mean(0) for s in resamples]);curves={}
    for name in ('Fixed budgets','Token VoC','Joint VoC'):
        indices=[ids.index(x) for x in a['groups'][name]]
        curves[name]=fitted_slice(points,indices,draws,'full_generated_tokens') if len(indices)>=5 else None
    output.mkdir(parents=True,exist_ok=False)
    report=dict(status='complete',curves=curves,source_analysis_sha256=digest(analysis_path),source_sha256=digest(__file__),
        backbone='Qwen3-0.6B frozen',questions=a['questions'],samples_added=False,
        used_for_model_or_primary_selection=False,used_for_reported_savings=False,
        cross_model_scaling_law_identified=False,
        scope='Post-evaluation descriptive fit within each registered controlled slice. Leave-configuration-out selection checks interpolation across configurations on the same question bank, not generalization to new questions. No fit enters the three gain comparisons. No extrapolation or forced curve shape.')
    (output/'CURVE_FITS.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':INK,'axes.labelcolor':INK,'figure.facecolor':'white'})
    fig,axes=plt.subplots(1,3,figsize=(16.4,7.2));fig.subplots_adjust(top=.73,bottom=.26,left=.065,right=.98,wspace=.27)
    fig.text(.065,.94,'04 | Fitting the observed token-accuracy relationship',fontsize=21,weight='bold')
    fig.text(.065,.885,f"{a['questions']} fresh questions | Three controlled slices | Bounded fit inside each measured range",color=MUTED,fontsize=10)
    for ax,(name,c) in zip(axes,curves.items()):
        style(ax);color,marker=STYLES[name];rows=[points[ids.index(x)] for x in a['groups'][name]]
        ax.set_title(name,fontsize=12,weight='bold',pad=12);ax.set_xlabel('Full generated tokens / question');ax.set_ylabel('Answer accuracy (%)')
        if c is None:
            ax.scatter([r['full_generated_tokens'] for r in rows],[100*r['accuracy'] for r in rows],color=color,marker=marker,s=65,edgecolors='white',linewidths=.6,zorder=4)
            ax.text(0,-.22,f'Only{len(rows)} measured configurations; no curve fit.\nAt least five are required by the descriptive-fit protocol.',transform=ax.transAxes,fontsize=8.5,color=MUTED,va='top');continue
        lo=[];hi=[]
        for b in c['uncertainty']:
            band=b['conditional_percentile_band']
            lo.append(np.nan if band is None else 100*band[0]);hi.append(np.nan if band is None else 100*band[1])
        ax.fill_between(c['grid'],lo,hi,color=color,alpha=.13,lw=0)
        # Keep unsuccessful fits visible as dashed diagnostics, not evidence
        # of a scaling relationship or points silently removed from a frontier.
        supported=c['improves_over_constant_cv']
        ax.plot(c['grid'],100*np.asarray(c['fitted_accuracy']),color=color,lw=2,ls='-' if supported else '--')
        ax.scatter([r['full_generated_tokens'] for r in rows],[100*r['accuracy'] for r in rows],color=color,marker=marker,
            s=65,edgecolors='white',linewidths=.6,zorder=4)
        ax.set_title(name,fontsize=12,weight='bold',pad=12)
        ax.set_xlabel('Full generated tokens / question');ax.set_ylabel('Answer accuracy (%)')
        cv=np.sqrt(c['selected']['leave_configuration_out_mse'])*100
        constant=np.sqrt(c['constant_leave_configuration_out_mse'])*100
        ax.text(0,-.22,f'Leave-configuration-out RMSE: {cv:.2f} pp\nConstant predictor: {constant:.2f} pp | '+('fit improves' if supported else 'fit does not improve'),
            transform=ax.transAxes,fontsize=8.5,color=MUTED,va='top')
    fig.text(.065,.08,'Dots are measurements; lines are bounded logistic quadratics in log tokens. Dashed fits fail to improve over a constant in configuration holdout.',fontsize=8.5,color=MUTED)
    fig.text(.065,.045,'Bands are exploratory paired-block percentiles conditional on in-range resamples. They do not account for selecting the ridge penalty.',fontsize=8.5,color=MUTED)
    fig.text(.065,.01,'One backbone does not establish a universal scaling law. Shapes are not forced; reported gains use raw means and exact mixtures.',fontsize=8.5,color=MUTED)
    save(fig,output/'04-descriptive-token-curves');return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('analysis','output'):p.add_argument('--'+k,required=True)
    a=p.parse_args();r=fit_curves(a.analysis,a.output)
    print(json.dumps({k:dict(cv_rmse_pp=100*np.sqrt(v['selected']['leave_configuration_out_mse']),improves_over_constant=v['improves_over_constant_cv']) if v is not None else dict(fitted=False,reason='fewer than five actual configurations') for k,v in r['curves'].items()}))
