"""Keep every measured block and expose slow-request tails without deletion."""
from pathlib import Path
import argparse,csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.audit_compare_study import digest,require
from scripts.plot_dense_stop import INK,MUTED,style,save
from voc_controller.pipeline import read_jsonl


def trace(public,output):
    public,output=Path(public),Path(output);a=json.loads((public/'analysis/ANALYSIS.json').read_text())
    require(json.loads((public/'AUDIT.json').read_text())['status']=='passed','Require audited real completions')
    output.mkdir(parents=True,exist_ok=False);rows=[];hashes={}
    for point in a['points']:
        cid=point['configuration_id'];path=public/'run/test'/cid.split('::')[-1]/'batches.jsonl';hashes[str(path)]=digest(path)
        for b in read_jsonl(path):
            q=max(b['queries'],key=lambda q:q['latency_seconds']);wall=b['wall_seconds'];last=q['latency_seconds']
            require(-1e-7<=wall-last<.1,'Batch wall and last request clock do not reconcile')
            rows.append(dict(configuration_id=cid,block_index=b['block_index'],batch_seconds=wall,
                mean_response_seconds=float(np.mean([r['latency_seconds'] for r in b['queries']])),
                mean_full_generated_tokens=float(np.mean([r['full_generated_tokens'] for r in b['queries']])),
                slowest_request_id=q['problem_id'],slowest_request_seconds=last,
                slowest_request_full_generated_tokens=q['full_generated_tokens'],slowest_request_action=q['decision']['action_id'],
                slowest_request_correct=q['correct'],requests_with_at_least4000_full_tokens=sum(r['full_generated_tokens']>=4000 for r in b['queries']),
                batch_correct=sum(r['correct'] for r in b['queries'])))
    require(len(rows)==len(a['points'])*a['blocks'],'Keep every physical block')
    primary=a['primary_direct_contrast']['candidate'];baseline=a['primary_direct_contrast']['baseline']
    secondary=next(p['configuration_id'] for p in a['points'] if '::DenseStop_tokens_price_0.04_' in p['configuration_id'])
    selected=[baseline,primary,secondary];labels=['Fixed512','Registered primary: joint0.12','Prespecified secondary: token0.04'];colors=['#8294aa','#365bff','#008f91']
    require(len(set(selected))==3,'Use three distinct registered configurations')
    report=dict(status='complete',questions=a['questions'],blocks=a['blocks'],configuration_count=len(a['points']),rows=rows,
        displayed_configurations=selected,all_requests_retained=True,questions_dropped=0,raw_sha256=hashes,
        source_analysis_sha256=digest(public/'analysis/ANALYSIS.json'),source_sha256=digest(__file__),
        scope='Post-evaluation descriptive clock trace, not a causal ablation or a new efficient policy. Every block and output remains charged; large outputs are not deleted or replaced. The4000-full-token marker only highlights observed requests, not a trained threshold or an action-effect estimate.')
    (output/'TAIL_TRACE.json').write_text(json.dumps(report,indent=2)+'\n')
    with (output/'all-blocks.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':INK,'axes.labelcolor':INK,'figure.facecolor':'white'})
    fig,axes=plt.subplots(2,1,figsize=(11,8.3),sharex=True);fig.subplots_adjust(left=.095,right=.98,top=.79,bottom=.29,hspace=.30)
    fig.text(.095,.955,'BATCH = 8 / EVERY PHYSICAL BLOCK RETAINED',fontsize=10,color='#365bff',weight='bold')
    fig.text(.095,.901,'A few long completions change GPU occupancy',fontsize=21,weight='bold')
    fig.text(.095,.851,f"{a['questions']} fresh questions | same blocks | all generation and controller work charged",fontsize=10,color=MUTED)
    x=np.arange(a['blocks']);width=.25;maxwall=0.
    for ax,key in zip(axes,('batch_seconds','mean_response_seconds')):
        style(ax)
        for j,(cid,label,color) in enumerate(zip(selected,labels,colors)):
            blocks=sorted((r for r in rows if r['configuration_id']==cid),key=lambda r:r['block_index']);require([r['block_index'] for r in blocks]==list(range(a['blocks'])),'Missing displayed block')
            values=[r[key] for r in blocks];positions=x+(j-1)*width;ax.bar(positions,values,width,color=color,label=label)
            if key=='batch_seconds':
                maxwall=max(maxwall,max(values))
                for pos,r in zip(positions,blocks):
                    if r['slowest_request_full_generated_tokens']>=4000:
                        ax.annotate(f"{r['slowest_request_full_generated_tokens']:,}T",(pos,r[key]),xytext=(0,8),textcoords='offset points',ha='center',fontsize=9,weight='bold')
        ax.set_ylabel('Physical batch seconds' if key=='batch_seconds' else 'Mean response seconds')
    axes[0].set_ylim(0,maxwall*1.25);axes[1].set_xticks(x,[f'{i+1}' for i in x]);axes[1].set_xlabel('Common eight-question block')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.54,.125),ncol=1,frameon=False,fontsize=9)
    fig.text(.095,.072,'Labels mark slowest requests with at least4,000 full generated tokens. All19 configurations are in the CSV.',fontsize=8.5,color=MUTED)
    fig.text(.095,.032,'Observed tails are kept. These bars do not isolate action effects from serving variability or prove a scheduler fix.',fontsize=8.5,color=MUTED)
    save(fig,output/'08-per-block-tail')
    (output/'FIGURE_PROVENANCE.json').write_text(json.dumps(dict(source_sha256=digest(__file__),trace_sha256=digest(output/'TAIL_TRACE.json'),
        files={p.name:digest(p) for p in output.iterdir() if p.is_file()}),indent=2)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--public',required=True);p.add_argument('--output',required=True);a=p.parse_args();r=trace(a.public,a.output)
    print(json.dumps(dict(status=r['status'],retained_blocks=len(r['rows']),questions_dropped=0)))
