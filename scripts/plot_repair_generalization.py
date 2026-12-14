"""Visualize audited training diagnostics without selecting a new controller."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.audit_compare_study import digest,require
from scripts.plot_dense_stop import INK,MUTED,style,save


def plot(source,output):
    source,output=Path(source),Path(output);a=json.loads(source.read_text())
    require(a['status']=='complete' and a['post_hoc_training_diagnosis'] and not a['current_frozen_confirmation_outcomes_used'],
        'Training-only diagnosis required')
    output.mkdir(parents=True,exist_ok=False)
    rows=[r for r in a['forecast_diagnostics'] if r['round']=='round-long']
    oof=[r for r in rows if r['evaluation']=='new_question_oof'];fit=[r for r in rows if r['evaluation']=='same_questions_seen_in_final_fit']
    require([r['action'] for r in oof]==[r['action'] for r in fit],'Changed paired action grid')
    labels=[r['action'].replace('CONTINUE','C') for r in oof];x=np.arange(len(labels));width=.25
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':INK,'axes.labelcolor':INK,'figure.facecolor':'white'})
    fig,axes=plt.subplots(2,2,figsize=(13,10.8));fig.subplots_adjust(top=.80,bottom=.22,left=.085,right=.98,wspace=.28,hspace=.48)
    fig.text(.085,.955,'DEVELOPMENT DIAGNOSTICS / NO NEW GPU REQUESTS',fontsize=10,color='#365bff',weight='bold')
    fig.text(.085,.902,'What the repair model has not learned yet',fontsize=24,weight='bold')
    fig.text(.085,.855,'128 training-bank questions | Four true paired rollouts | Fit and held-out predictions kept separate',fontsize=10,color=MUTED)
    for ax in axes.ravel():style(ax)
    ax=axes[0,0]
    ax.bar(x-width/2,[100*r['marginal']['trial_weighted_prediction'] for r in oof],width,color='#365bff',label='OOF mean forecast')
    ax.bar(x+width/2,[100*r['marginal']['observed_rate'] for r in oof],width,color='#008f91',label='Observed rollout rate')
    ax.set_xticks(x,labels);ax.set_ylim(0,105);ax.set_ylabel('Success probability / rate (%)');ax.set_title('01 | Forecasts are optimistic on held-out questions',loc='left',fontsize=11,pad=13)
    ax.legend(frameon=False,fontsize=8,loc='upper left')
    ax=axes[0,1]
    for ys,label,color,offset in [(fit,'Final model saw these questions','#008f91',-.13),(oof,'Question held out from parent fit','#365bff',.13)]:
        ax.bar(x+offset,[r['marginal']['brier'] for r in ys],.25,color=color,label=label)
    ax.set_xticks(x,labels);ax.set_ylabel('Marginal Bernoulli Brier score');ax.set_ylim(0,max(r['marginal']['brier'] for r in rows)*1.2)
    ax.set_title('02 | Fitting scores do not transfer to new questions',loc='left',fontsize=11,pad=13);ax.legend(frameon=False,fontsize=8,loc='upper right')
    ax=axes[1,0];s=a['label_support'][0];values=[s['zero_repair_trial_prefixes'],s['at_most_one_repair_trial_prefixes'],s['zero_harm_trial_prefixes'],s['at_most_one_harm_trial_prefixes']]
    ax.bar(np.arange(4),values,color=['#365bff','#aabaff','#008f91','#98d0d1'],width=.65)
    ax.set_xticks(np.arange(4),['No repair\ntrial','At most one\nrepair trial','No harm\ntrial','At most one\nharm trial'],fontsize=8)
    ax.set_ylim(0,128);ax.set_ylabel('Training prefixes out of128');ax.set_title('03 | Conditional events are sparse at each prefix',loc='left',fontsize=11,pad=13)
    for i,v in enumerate(values):ax.text(i,v+3,str(v),ha='center',fontsize=10,weight='bold')
    ax=axes[1,1];gain_rows=oof[1:]
    vals=[r['gain']['spearman'] for r in gain_rows];xx=np.arange(len(vals))
    ax.bar(xx,vals,color='#365bff',width=.55);ax.set_xticks(xx,[r['action'].replace('CONTINUE','C') for r in gain_rows])
    ax.set_ylim(-.05,.55);ax.set_ylabel('Spearman correlation with observed paired gain')
    ax.set_title('04 | State-specific gain ranking remains weak',loc='left',fontsize=11,pad=13)
    for i,v in enumerate(vals):ax.text(i,v+.02,f'{v:.3f}',ha='center',fontsize=10,weight='bold')
    fig.text(.085,.13,'Repair/harm trial counts share the same four STOP outcomes. Categories overlap; the bars should not be added.',fontsize=8.5,color=MUTED)
    fig.text(.085,.095,'OOF excludes each question from its parent fit; upstream data and selection are reused. This is not a fully nested or independent test.',fontsize=8.5,color=MUTED)
    fig.text(.085,.06,'All forecasts and actual paired labels are retained. These panels diagnose support and generalization; they do not change a selector or gate.',fontsize=8.5,color=MUTED)
    fig.text(.085,.025,'Four repeats give a coarse label at each prefix. No current frozen-confirmation outcome is used in this training-only analysis.',fontsize=8.5,color=MUTED)
    save(fig,output/'repair-generalization')
    (output/'FIGURE_PROVENANCE.json').write_text(json.dumps(dict(source_json_sha256=digest(source),source_sha256=digest(__file__),
        observations_added=False,test_outcomes_used=False,files={p.name:digest(p) for p in output.iterdir() if p.is_file()}),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True);a=p.parse_args();plot(a.source,a.output)
