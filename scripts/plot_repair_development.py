"""Keep all completed representation rounds and their development failures."""
from pathlib import Path
import argparse,csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.audit_compare_study import digest,require
from scripts.plot_comparison import fixed_mixture_envelope


def plot(public,output):
    public,output=Path(public),Path(output)
    audit=json.loads((public/'TRAINING_AUDIT.json').read_text());require(audit['status']=='passed','Require independent weight/head checks')
    rounds=[];source={}
    for name in ('round-short','round-long'):
        p=public/'run'/name/'PRIMARY_LOCK.json'
        if not p.exists():continue
        require(name in audit['rounds'],'Unverified completed round')
        r=json.loads(p.read_text());require(r['status']=='complete' and not r['test_outcomes_read'],'Invalid development record')
        source[str(p)]=digest(p);rounds.append((name,r))
    require(bool(rounds),'No completed training round');output.mkdir(parents=True,exist_ok=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':'#172b43','axes.labelcolor':'#172b43','figure.facecolor':'white'})
    fig,axes=plt.subplots(1,len(rounds)+1,figsize=(6.1*(len(rounds)+1),6.7),squeeze=False)
    axes=axes[0];fig.subplots_adjust(top=.73,bottom=.26,left=.06,right=.97,wspace=.28)
    fig.text(.06,.95,'PAIRED REPAIR / TRAINING DIAGNOSTICS',fontsize=10,color='#365bff',weight='bold')
    fig.text(.06,.89,'Development performance decides whether to evaluate',fontsize=22,weight='bold')
    fig.text(.06,.83,'128 new question-held-out predictions | 1,024 fitting questions | frozen answering Qwen3-0.6B / L4',fontsize=10,color='#6e8095')
    rows=[];summaries=[]
    for ax,(name,r),color in zip(axes,rounds,('#365bff','#008f91')):
        controls=r['controls'];candidates=r['operating_points'][1:]
        for family,items in [('control',controls),('candidate',r['operating_points'])]:
            for i,row in enumerate(items):rows.append(dict(round=name,family=family,name=row.get('name',f"price{row.get('price')}"),
                price=row.get('price'),mc_full_generated_tokens=row['mc_full_generated_tokens'],mc_accuracy=row['mc_accuracy']))
        allrows=controls+candidates;grid=np.linspace(min(x['mc_full_generated_tokens'] for x in allrows),max(x['mc_full_generated_tokens'] for x in allrows),180)
        for group,label,c,marker in [(controls,'Complete control frontier','#8494a8','o'),(candidates,'Positive-price controller',color,'D')]:
            x=np.array([p['mc_full_generated_tokens'] for p in group]);y=np.array([p['mc_accuracy'] for p in group])
            yy=np.array([fixed_mixture_envelope(x[:,None],y[:,None],np.array([cap]))[0] for cap in grid])
            ax.plot(grid,yy*100,color=c,lw=2,label=label)
            ax.scatter(x,y*100,s=24 if group is controls else 45,marker=marker,color=c,edgecolors='white',linewidths=.45,zorder=4,alpha=.75)
        ref=r['reference'];ax.axvline(ref['mc_full_generated_tokens'],ls=':',color='#ad842b',lw=1.3,label='Fixed512 token cap')
        primary=next(p for p in candidates if p['price']==r['primary_price'])
        ax.scatter(primary['mc_full_generated_tokens'],100*primary['mc_accuracy'],s=125,facecolors='none',edgecolors='#172b43',lw=1.2,zorder=6,label='Training-selected primary')
        gap=r['same_token_advantage_pp'];g='unreachable' if gap is None else f'{gap:+.2f}pp'
        ax.set_title(f"{len(r['allowed_actions'])} actions | same-token gap {g}",loc='left',fontsize=12,pad=17)
        ax.set_xlabel('Monte Carlo full generated tokens / question');ax.set_ylabel('Monte Carlo answer accuracy (%)')
        summaries.append(dict(round=name,allowed_actions=r['allowed_actions'],same_token_advantage_pp=gap,
            engineering_gate_passed=r['engineering_gate_passed'],primary_price=r['primary_price'],wall_seconds=r['wall_seconds']))
    ax=axes[-1]
    for name,r in rounds:
        color='#365bff' if name=='round-short' else '#008f91';hist=[]
        for model in [*(f'outer-{i}' for i in range(4)),'final']:
            p=public/'run'/name/model/'controller.json';record=json.loads(p.read_text());source[str(p)]=digest(p)
            history=record['history'];require([x['epoch'] for x in history]==[1,2,3,4],'Changed four-epoch training recipe')
            values=[x['loss'] for x in history];hist.append(values);ax.plot(range(1,5),values,color=color,alpha=.2,lw=1)
        ax.plot(range(1,5),np.mean(hist,axis=0),color=color,marker='o',lw=2,label=f"{len(r['allowed_actions'])}-action mean (5 models)")
    ax.set_title('Fitting loss: every completed model',loc='left',fontsize=12,pad=17);ax.set_xlabel('Epoch');ax.set_ylabel('Composite fitting objective')
    ax.set_xticks([1,2,3,4]);ax.legend(frameon=False,fontsize=8.5)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False);ax.spines[['left','bottom']].set_color('#d4dfeb');ax.grid(color='#e1e8f0',lw=.7);ax.set_axisbelow(True);ax.tick_params(colors='#6e8095',labelsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.12),ncol=4,frameon=False,fontsize=9)
    fig.text(.06,.075,'All control points and all positive prices remain. Lines are expected whole-policy mixtures; the engineering gate is +2pp.',fontsize=9,color='#6e8095')
    fig.text(.06,.04,'Development only: four repeated outcomes per new question, shared upstream training, no independent serving claim.',fontsize=9,color='#6e8095')
    fig.text(.06,.01,'Decreasing fitting loss is not evidence of higher held-out accuracy. No new experimental observations are created by this plot.',fontsize=8.5,color='#6e8095')
    for ext in ('png','svg'):fig.savefig(output/f'repair-development.{ext}',dpi=280,bbox_inches='tight',pad_inches=.18)
    plt.close(fig)
    with (output/'operating-points.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    details=dict(status='complete',rounds=summaries,raw_source_sha256=source,source_sha256=digest(__file__),
        training_audit_sha256=digest(public/'TRAINING_AUDIT.json'),independent_test_result=False,observations_added=False)
    (output/'DEVELOPMENT.json').write_text(json.dumps(details,indent=2)+'\n');return details


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--public',required=True);p.add_argument('--output',required=True);a=p.parse_args();r=plot(a.public,a.output)
    print(json.dumps(dict(status=r['status'],completed_rounds=len(r['rounds']))))
