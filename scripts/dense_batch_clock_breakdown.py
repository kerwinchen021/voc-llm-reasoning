"""Describe measured batch clocks, with no counterfactual speed-up attribution."""
from pathlib import Path
import argparse,csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.audit_compare_study import digest,require


def render(public,output):
    public,output=Path(public),Path(output)
    audit=json.loads((public/'AUDIT.json').read_text())
    data=json.loads((public/'analysis/ANALYSIS.json').read_text())
    require(audit['status']=='passed' and data['status']=='complete','Require audited clocks')
    output.mkdir(parents=True,exist_ok=False);rows=[];raw={}
    for p in data['points']:
        name=p['configuration_id'].split('::')[-1];path=public/'run/test'/name/'batches.jsonl'
        blocks=[json.loads(s) for s in path.read_text().splitlines()];raw[str(path)]=digest(path)
        require(all(len(b['queries'])==8 for b in blocks),'Changed physical batch size')
        mean=lambda xs:float(np.mean(xs))
        wall=mean([b['wall_seconds'] for b in blocks])
        prefix=mean([b['prefix_stage_wall_seconds'] for b in blocks])
        features=mean([b['feature_stage']['wall_seconds'] for b in blocks])
        controller=mean([b['controller_stage_wall_seconds'] for b in blocks])
        response=mean([q['latency_seconds'] for b in blocks for q in b['queries']])
        tokens=mean([q['full_generated_tokens'] for b in blocks for q in b['queries']])
        require(abs(response-p['request_latency_mean_seconds'])<1e-8 and abs(tokens-p['full_generated_tokens'])<1e-8,'Analysis clock/token mismatch')
        gap=wall-response;post=response-prefix-features-controller
        require(gap>=-1e-6 and post>=-1e-6,'Invalid clock decomposition')
        gpu=wall/8*audit['price']['gpu_usd_per_hour']/3600
        require(abs(gpu-p['gpu_usd_per_query'])<1e-10,'Physical GPU cost mismatch')
        rows.append(dict(configuration_id=p['configuration_id'],batch_seconds=wall,prefix_seconds=prefix,
            feature_seconds=features,controller_seconds=controller,mean_response_seconds=response,
            mean_post_decision_response_seconds=post,batch_minus_mean_response_seconds=gap,
            clock_gap_fraction=gap/wall,mean_full_generated_tokens=tokens,gpu_usd_per_1000=gpu*1000,
            accuracy=p['accuracy']))
    primary=data['primary_direct_contrast']['candidate'];baseline=data['primary_direct_contrast']['baseline']
    joint=next(r['configuration_id'] for r in rows if r['configuration_id'].endswith('::DenseStop_joint_price_0.12_batch_8'))
    candidate=joint if joint!=primary else next(r['configuration_id'] for r in rows if r['configuration_id'].endswith('::DenseStop_tokens_price_0.04_batch_8'))
    index={r['configuration_id']:r for r in rows};selected=[index[x] for x in (baseline,primary,candidate)]
    label=lambda cid:('joint' if '_joint_' in cid else 'token')+cid.split('_price_')[-1].split('_batch_')[0]
    result=dict(status='complete',configuration_count=len(rows),rows=rows,raw_sha256=raw,
        source_sha256=digest(__file__),audit_sha256=digest(public/'AUDIT.json'),
        scope='Clock identities on actual full batches. The batch-minus-mean-response gap is descriptive; it is not a measured causal effect of padding, actions, scheduling or a hypothetical implementation. Every controller/encoder overhead remains charged. The registered primary is identified by the source analysis; other inspected settings are secondary. Accuracy ties do not establish equivalence.')
    (output/'BATCH_CLOCKS.json').write_text(json.dumps(result,indent=2)+'\n')
    with (output/'batch-clocks.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':'#172b43','axes.labelcolor':'#172b43','figure.facecolor':'white'})
    fig,axes=plt.subplots(1,3,figsize=(14.4,6.5));fig.subplots_adjust(top=.75,bottom=.27,left=.07,right=.98,wspace=.4)
    fig.text(.07,.94,'BATCH = 8 / MEASURED CLOCKS',fontsize=10,weight='bold',color='#365bff')
    fig.text(.07,.875,'Token savings and batch throughput differ',fontsize=23,weight='bold')
    fig.text(.07,.82,f"{data['questions']} fresh questions | Qwen3-0.6B / L4 | controller work fully charged",fontsize=10,color='#6e8095')
    labels=['Fixed512','Primary\n'+label(primary),'Secondary\n'+label(candidate)];colors=['#8193aa','#365bff','#008f91'];x=np.arange(3)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False);ax.spines[['bottom','left']].set_color('#d4dfeb')
        ax.set_xticks(x,labels,fontsize=9);ax.tick_params(colors='#6e8095');ax.grid(axis='y',color='#e1e8f0',lw=.7);ax.set_axisbelow(True)
    for ax,key,title in zip(axes[:2],['mean_full_generated_tokens','mean_response_seconds'],['Full generated tokens / question','Mean response time (seconds)']):
        values=[r[key] for r in selected];ax.bar(x,values,color=colors,width=.62)
        for i,v in enumerate(values):ax.text(i,v*1.025,f'{v:.1f}',ha='center',fontsize=10,weight='bold')
        ax.set_ylim(0,max(values)*1.19);ax.set_title(title,fontsize=11,pad=14,loc='left')
    ax=axes[2];bottom=np.zeros(3)
    for key,label,color in [('prefix_seconds','Shared prefix','#b9c9db'),
        ('feature_seconds','Encoder','#cfb0da'),('controller_seconds','Decision','#e1bd7d'),
        ('mean_post_decision_response_seconds','Mean response after decision','#4c82bd'),
        ('batch_minus_mean_response_seconds','Batch minus mean response','#183f6b')]:
        values=np.array([r[key] for r in selected]);ax.bar(x,values,bottom=bottom,color=color,width=.62,label=label);bottom+=values
    for i,v in enumerate(bottom):ax.text(i,v+.45,f'{v:.2f}s',ha='center',fontsize=10,weight='bold')
    ax.set_ylim(0,max(bottom)*1.19);ax.set_title('Physical batch elapsed time (seconds)',fontsize=11,pad=14,loc='left')
    fig.legend(*ax.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.52,.14),ncol=3,frameon=False,fontsize=9)
    ref=index[baseline];j=index[joint]
    savings=[100*(1-j[k]/ref[k]) for k in ('mean_full_generated_tokens','mean_response_seconds','batch_seconds')]
    fig.text(.07,.09,f'Joint0.12 savings vs Fixed512: {savings[0]:+.1f}% tokens / {savings[1]:+.1f}% mean response / {savings[2]:+.1f}% batch GPU time.',fontsize=9,color='#172b43')
    fig.text(.07,.05,f'Bars are clock identities, not a causal padding experiment. All{len(rows)} measured configurations are exported in CSV.',fontsize=8.5,color='#6e8095')
    fig.text(.07,.015,'The registered primary and secondary roles are preserved. Matched sample accuracy does not establish population equivalence.',fontsize=8.5,color='#6e8095')
    files=[]
    for ext in ('png','svg'):
        p=output/f'05-batch-clock-breakdown.{ext}';fig.savefig(p,dpi=280,bbox_inches='tight',pad_inches=.18);files.append(p)
    plt.close(fig)
    (output/'FIGURE_PROVENANCE.json').write_text(json.dumps(dict(source_sha256=digest(__file__),
        source_clocks_sha256=digest(output/'BATCH_CLOCKS.json'),files={p.name:digest(p) for p in files}),indent=2)+'\n')
    return dict(status='complete',configurations=len(rows))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--public',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    print(json.dumps(render(a.public,a.output)))
