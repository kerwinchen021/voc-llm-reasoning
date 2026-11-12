"""Exploratory train-only label-noise and mean-only action-value diagnostics."""
import json
from pathlib import Path
import numpy as np
from scripts.audit_compare_study import digest,require
from scripts.transition_gain_data import paired_items
from scripts.transition_gain_head import ACTIONS
from scripts.validate_transition_gain import value_metrics
from voc_controller.pipeline import read_jsonl


def analyze():
    public=Path('artifacts/transition-gain-development-20261112');root=Path('artifacts/advantage-voc-20261112/run')
    new=paired_items(json.loads((root/'training/new-training-items.json').read_text()),read_jsonl(root/'training/resource-batches.jsonl'))
    result=json.loads((public/'run/REPORT.json').read_text());selected=result['selected_index']
    validate=json.loads((public/'VALIDATION.json').read_text());require(validate['status']=='passed','Validate trained heads first')
    old=json.loads((root/'model/full_ridge1000/OOF_PREDICTIONS.json').read_text())
    fresh=json.loads((public/f'run/candidate-{selected}/OOF_PREDICTIONS.json').read_text())
    delta=np.array([[[r['paired_outcomes'][a][k]-r['paired_outcomes']['STOP'][k] for k in (0,1)] for a in ACTIONS] for r in new],float)
    macro=delta.mean(2);constant=np.zeros_like(macro)
    for fold in range(4):
        held=np.array([(i//8)%4==fold for i in range(256)])
        constant[held]=macro[~held].mean(0)
    mean_only=[]
    for i,r in enumerate(new):
        row={a:dict(v) for a,v in old[r['state']['problem_id']].items()}
        row['STOP']['gain_over_stop']=0.
        for j,a in enumerate(ACTIONS):row[a]['gain_over_stop']=float(constant[i,j])
        mean_only.append(row)
    metrics={'Original state head':value_metrics(new,[old[r['state']['problem_id']] for r in new]),
        'New correction/harm head':value_metrics(new,[fresh[r['state']['problem_id']] for r in new]),
        'Mean-only OOF diagnostic':value_metrics(new,mean_only)}
    rng=np.random.default_rng(20261112);noise_draws=[];between_draws=[]
    for _ in range(20):
        blocks=rng.integers(0,32,(500,32));ids=(blocks[:,:,None]*8+np.arange(8)).reshape(500,256)
        sample=delta[ids];x,y=sample[:,:,:,0],sample[:,:,:,1]
        noise_draws.append(((x-y)**2).mean(1)/4)
        between_draws.append(((x-x.mean(1,keepdims=True))*(y-y.mean(1,keepdims=True))).sum(1)/255)
    noise_draws=np.concatenate(noise_draws);between_draws=np.concatenate(between_draws)
    rows=[]
    for j,a in enumerate(ACTIONS):
        x,y=delta[:,j,0],delta[:,j,1]
        rows.append(dict(action=a,observed_two_repeat_gain_variance=float(np.var(macro[:,j],ddof=1)),
            estimated_noise_variance_of_mean=float(np.mean((x-y)**2)/4),
            noise_variance_bootstrap_95=np.quantile(noise_draws[:,j],[.025,.975]).tolist(),
            estimated_between_prefix_gain_variance=float(np.cov(x,y,ddof=1)[0,1]),
            between_prefix_variance_bootstrap_95=np.quantile(between_draws[:,j],[.025,.975]).tolist()))
    report=dict(status='complete_exploratory_training_diagnostic',source_sha256=digest(__file__),questions=256,paired_repeats=2,
        bootstrap_draws=10000,bootstrap_unit='Common8-question blocks; fixed paired seeds',
        source_validation_sha256=digest(public/'VALIDATION.json'),selected_model_index=selected,
        value_metrics=metrics,variance_diagnostics=rows,test_outcomes_used=False,new_gpu_started=False,
        scope='Training diagnostics after A64/B64, not independent validation. Mean-only gains use the other192 questions per fold and no state inputs; it is not a measured serving controller. Cross-repeat covariance estimates variation of expected action gains under independent-seed assumptions; finite-sample estimates/intervals may be negative although true variance cannot. Estimated noise is not a certified irreducible floor.')
    (public/'NOISE_DIAGNOSTICS.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


def plot(report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    public=Path('artifacts/transition-gain-development-20261112');reg=json.loads((public/'REGISTRATION.json').read_text())
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'text.color':'#25364c','axes.labelcolor':'#25364c','axes.edgecolor':'#b9c5d3'})
    fig,axes=plt.subplots(1,2,figsize=(14,6.5));fig.subplots_adjust(left=.12,right=.96,top=.72,bottom=.23,wspace=.42)
    fig.suptitle('Why the efficiency advantage is still unstable',x=.12,y=.96,ha='left',fontsize=20,fontweight='bold')
    fig.text(.12,.88,'TRAINING DIAGNOSTICS · 256 prefixes · two paired outcomes per action · no new GPU evaluation',fontsize=10.5,color='#61758e')
    names=['Continue128','Continue512','Continue1536','Restart512'];yy=np.arange(4)
    corrections=np.array([reg['paired_transition_counts'][a]['corrections'] for a in ACTIONS])
    harm=np.array([reg['paired_transition_counts'][a]['harmful_continuations'] for a in ACTIONS])
    axes[0].barh(yy,-harm,color='#c74a58',height=.52,label='Correct STOP changed to wrong')
    axes[0].barh(yy,corrections,color='#3179a8',height=.52,label='Wrong STOP corrected')
    axes[0].axvline(0,color='#6b7e92',lw=.9);axes[0].set_yticks(yy,names);axes[0].invert_yaxis()
    for y,c,h in zip(yy,corrections,harm):
        axes[0].text(c+2,y,str(c),va='center',fontsize=10)
        axes[0].text(-h-2,y,str(h),va='center',ha='right',fontsize=10)
    axes[0].set_xlim(-60,90);axes[0].set_xlabel('Observed outcome changes vs paired STOP')
    axes[0].set_title('a  Restart has a larger harm burden',loc='left',fontsize=12,fontweight='bold',pad=16)
    axes[0].legend(loc='upper left',bbox_to_anchor=(-.1,-.15),frameon=False,fontsize=8.1,ncol=2,columnspacing=1.,handlelength=1.4)
    keys=list(report['value_metrics']);mse=[report['value_metrics'][k]['gain_mse'] for k in keys]
    bars=axes[1].bar(np.arange(3),mse,color=['#8b9bb0','#3179a8','#d3b269'],width=.56)
    axes[1].set_xticks(np.arange(3),['Original\nstate head','Correction / harm\nstate head','Mean-only\nOOF control'])
    axes[1].set_ylim(0,max(mse)*1.25);axes[1].set_ylabel('Mean squared error of action-gain estimates')
    axes[1].set_title('b  Prediction remains a separate hurdle',loc='left',fontsize=12,fontweight='bold',pad=16)
    for b,v in zip(bars,mse):axes[1].text(b.get_x()+b.get_width()/2,v+.003,f'{v:.4f}',ha='center')
    for ax in axes:ax.grid(axis='x' if ax is axes[0] else 'y',color='#e7ecf2',lw=.7);ax.set_axisbelow(True)
    fig.text(.12,.077,'Left: 512 paired outcomes per action on 256 training prefixes. Counts are paired observations, not independent questions.',fontsize=8.2,color='#61758e')
    fig.text(.12,.04,'Right: question-held-out gain predictions versus two-repeat MC labels. Better prediction has not passed the resource-frontier gate.',fontsize=8.2,color='#61758e')
    for ext in ('png','pdf','svg'):fig.savefig(public/('training-diagnosis.'+ext),dpi=240,facecolor='white')
    plt.close(fig)
    (public/'DIAGNOSTIC_FIGURE_PROVENANCE.json').write_text(json.dumps(dict(source_sha256=digest(__file__),
        source_noise_diagnostics_sha256=digest(public/'NOISE_DIAGNOSTICS.json'),
        visual_qa_pending=True,test_results_shown=False,files={('training-diagnosis.'+e):digest(public/('training-diagnosis.'+e)) for e in ('png','pdf','svg')}),indent=2)+'\n')


if __name__=='__main__':
    report=analyze();plot(report);print(json.dumps(report['value_metrics']))
