"""Show a frozen old-cohort curve and its pre-unblinding prediction challenge."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.audit_compare_study import digest,require
from scripts.dense_curve_transfer import ART,predict
from scripts.plot_dense_stop import INK,MUTED,style,save


def plot(public):
    public=Path(public);r=json.loads((public/'TRANSFER.json').read_text());m=json.loads((public/'FROZEN_MODEL.json').read_text())
    require(r['status']=='complete' and not r['target_fit_or_calibration'] and not r['cohorts_pooled'],'Require frozen transfer check')
    old=m['old_fixed_budget_points'];new=r['rows'];out=public/'figures';out.mkdir(exist_ok=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':INK,'axes.labelcolor':INK,'figure.facecolor':'white'})
    fig,axes=plt.subplots(1,2,figsize=(14.5,7.2));fig.subplots_adjust(top=.73,bottom=.25,left=.07,right=.98,wspace=.25)
    fig.text(.07,.955,'EXPERIMENT 03 / FROZEN RESPONSE-CURVE CHALLENGE',fontsize=10,color='#365bff',weight='bold')
    fig.text(.07,.895,'Does the token-accuracy curve predict a new cohort?',fontsize=23,weight='bold')
    fig.text(.07,.84,f"Old64 and fresh{r['target_questions']} questions remain separate | Nine common fixed budgets | No new-cohort curve fitting",fontsize=10,color=MUTED)
    for ax in axes:style(ax)
    ax=axes[0];grid=np.geomspace(m['min_tokens'],m['max_tokens'],200)
    ax.plot(grid,100*predict(m,grid),color='#365bff',lw=2,label='Curve frozen on old64')
    ax.scatter([p['full_generated_tokens'] for p in old],[100*p['accuracy'] for p in old],color='#8394aa',marker='o',s=45,edgecolors='white',linewidths=.7,label='Old64 observations',zorder=4)
    ax.scatter([p['full_generated_tokens'] for p in new],[100*p['accuracy'] for p in new],color='#008f91',marker='D',s=55,edgecolors='white',linewidths=.7,label='Fresh-cohort observations',zorder=5)
    xmin=min(p['full_generated_tokens'] for p in old+new);xmax=max(p['full_generated_tokens'] for p in old+new)
    if xmin<m['min_tokens']:ax.axvspan(xmin,m['min_tokens'],color='#e6edf5',alpha=.8)
    if xmax>m['max_tokens']:ax.axvspan(m['max_tokens'],xmax,color='#e6edf5',alpha=.8)
    ax.set_xlabel('Full generated tokens / question');ax.set_ylabel('Answer accuracy (%)');ax.legend(frameon=False,fontsize=8,loc='lower right')
    ax.set_title('Observed relationship and frozen old fit',loc='left',fontsize=12,pad=14)
    ax=axes[1];inside=[p for p in new if p['inside_old_token_support']];allv=[]
    for key,color,marker,label in [('frozen_curve_prediction','#365bff','o','Frozen curve'),('old_constant_prediction','#d69343','^','Old constant')]:
        x=np.array([100*p[key] for p in inside]);y=np.array([100*p['accuracy'] for p in inside]);allv.extend(x.tolist()+y.tolist())
        ax.scatter(x,y,color=color,marker=marker,s=50,edgecolors='white',linewidths=.6,label=label,zorder=4)
    if allv:
        lo=min(allv)-2;hi=max(allv)+2;ax.plot([lo,hi],[lo,hi],color='#9caabd',ls='--',lw=1);ax.set_xlim(lo,hi);ax.set_ylim(lo,hi)
    ax.set_xlabel('Prediction made with old-cohort curve (%)');ax.set_ylabel('Fresh observed accuracy (%)')
    ax.set_title('Prediction check inside old token support',loc='left',fontsize=12,pad=14);ax.legend(frameon=False,fontsize=8)
    metric=lambda v:'unavailable' if v is None else f'{v:.2f} pp'
    fig.text(.07,.14,f"Supported target settings: {r['supported_configurations']}/9 | Curve RMSE: {metric(r['curve_rmse_pp'])} | Constant RMSE: {metric(r['constant_rmse_pp'])}",fontsize=10,weight='bold')
    fig.text(.07,.095,'Analysis plan and curve were pushed before opening fresh outcomes, after generation had started. No controller or formal primary was changed.',fontsize=8.5,color=MUTED)
    fig.text(.07,.055,'Gray bands are outside old token support; no prediction is made there. All nine observations remain in the main experiment and transfer CSV.',fontsize=8.5,color=MUTED)
    fig.text(.07,.015,'This is a descriptive aggregate prediction error, not nine IID experiments, a significance test or evidence of a universal cross-model scaling law.',fontsize=8.5,color=MUTED)
    save(fig,out/'frozen-curve-transfer')
    (out/'FIGURE_PROVENANCE.json').write_text(json.dumps(dict(source_sha256=digest(__file__),source_transfer_sha256=digest(public/'TRANSFER.json'),
        frozen_model_sha256=digest(public/'FROZEN_MODEL.json'),cohorts_pooled=False,observations_added=False,
        files={p.name:digest(p) for p in out.iterdir() if p.is_file()}),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--public',default=str(ART));a=p.parse_args();plot(a.public)
