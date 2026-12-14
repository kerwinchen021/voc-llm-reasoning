"""Plot audited nested-CV inference exchanges, explicitly as development data.

No independent test performance or comparison between different training-pool
sizes is inferred. Token costs include the prefix once. Full training-data
collection and CPU fitting costs belong to the separate experiment ledger.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from scripts.audit_compare_study import digest,require
from scripts.plot_comparison import save_figure
from scripts.plot_tradeoff_decisions import configure
from voc_controller.train_gain import load_training
from voc_controller.tradeoff import mixture_accuracy,randomized_frontier


def fixed_points(items):
    result=[]
    for action in ('STOP','CONTINUE','VERIFY','RESTART'):
        observed=[(len(r['state']['reasoning'])+1024*r['observed'][action if action in r['eligible'] else 'STOP'][1],
                   r['observed'][action if action in r['eligible'] else 'STOP'][0]) for r in items]
        result.append({'name':action,'mean_full_generated_tokens':sum(r[0] for r in observed)/len(items),
                       'accuracy':sum(r[1] for r in observed)/len(items)})
    return result


def render(report,output,font_path=None):
    zh=bool(font_path);configure('zh' if zh else 'en',font_path)
    points=sorted(((float(p),r) for p,r in report['by_price'].items()))
    colors={0.:'#64748b',.05:'#a855f7',.1:'#c2410c',.2:'#0284c7',.4:'#2563eb',.8:'#059669'}
    ref=points[0][1];gate=report['spending_gate'];primary=gate['outer_cv_primary']
    fig,axes=plt.subplots(1,2,figsize=(13,6.9),gridspec_kw={'width_ratios':[1.15,1]})
    fig.subplots_adjust(left=.075,right=.97,bottom=.26,top=.73,wspace=.34)
    fig.text(.065,.94,'新控制器：推理成本与准确率的取舍' if zh else
        'Refined controller: inference cost versus accuracy',fontsize=22)
    fig.text(.065,.87,(f"训练侧嵌套交叉验证 · {report['questions']}题 · 非独立测试结果" if zh else
        f"Training-side nested CV · {report['questions']} questions · NOT independent test results"),
        fontsize=13,color='#b45309',bbox={'facecolor':'#fffbeb','edgecolor':'#fcd34d','pad':7})
    ax=axes[0]
    xs=[r['full_generated_tokens'] for _,r in points];ys=[100*r['accuracy'] for _,r in points]
    ax.plot(xs,ys,'-',color='#94a3b8',lw=2.1)
    fixed=report.get('fixed_policy_points',[])
    if fixed:
        hull=randomized_frontier(fixed)
        ax.plot([p['mean_full_generated_tokens'] for p in hull],[100*p['accuracy'] for p in hull],
                '--',color='#475569',lw=1.4,label='固定规则混合' if zh else 'Fixed-rule mixtures')
        for p in fixed:
            if p['name']=='CONTINUE':continue
            ax.scatter(p['mean_full_generated_tokens'],100*p['accuracy'],marker='x',s=65,color='#475569',zorder=5)
            ax.annotate(p['name'].title(),(p['mean_full_generated_tokens'],100*p['accuracy']),
                        xytext=(5,9),textcoords='offset points',fontsize=9,color='#475569')
    ax.scatter(ref['reference_tokens'],100*ref['reference_accuracy'],color='#0f172a',s=70,marker='D',label='Continue',zorder=5)
    for price,r in points:
        ax.scatter(r['full_generated_tokens'],100*r['accuracy'],s=70,color=colors[price],zorder=4)
    ax.scatter(primary['full_generated_tokens'],100*primary['accuracy'],s=180,marker='*',
               color='#c2410c',zorder=6)
    ax.set_xlabel('每题完整生成 tokens（越左越省）' if zh else 'Full generated tokens / question (left = cheaper)')
    ax.set_ylabel('答案准确率（%）' if zh else 'Answer accuracy (%)')
    ax.set_title('同一控制器，六个计算价格' if zh else 'One controller, six computation prices',fontsize=13)
    ax.legend(loc='lower right',fontsize=10);ax.grid(alpha=.25)
    ax=axes[1]
    for price,r in points:
        x=r['token_saving_percent'];y=r['accuracy_change_pp']
        ax.scatter(x,y,s=150 if price==.1 else 65,color=colors[price],
                   marker='*' if price==.1 else 'o',zorder=4)
    fixed_relative=[(100*(1-p['mean_full_generated_tokens']/ref['reference_tokens']),
                      100*(p['accuracy']-ref['reference_accuracy'])) for p in fixed]
    for x,y in fixed_relative:ax.scatter(x,y,marker='x',s=55,color='#475569',zorder=3)
    all_x=[r['token_saving_percent'] for _,r in points]+[p[0] for p in fixed_relative]
    all_y=[r['accuracy_change_pp'] for _,r in points]+[p[1] for p in fixed_relative]
    xmin=min(-3,min(all_x)-4);xmax=max(10,max(all_x)+6)
    ymin=min(-3,min(all_y)-1);ymax=max(1,max(all_y)+1)
    ax.set(xlim=(xmin,xmax),ylim=(ymin,ymax));ax.axhline(0,color='#64748b',lw=1);ax.axvline(0,color='#64748b',lw=1)
    ax.axhspan(0,ymax,xmin=(0-xmin)/(xmax-xmin),color='#ecfdf5',zorder=0)
    ax.scatter(0,0,marker='D',color='#0f172a',s=60,zorder=5)
    ax.set_xlabel('相对 Continue 节省 tokens（%）' if zh else 'Token saving versus Continue (%)')
    ax.set_ylabel('准确率变化（百分点）' if zh else 'Accuracy change (percentage points)')
    ax.set_title('取舍：省多少，少答对多少' if zh else 'The exchange: saving versus accuracy change',fontsize=13)
    ax.grid(alpha=.25)
    fig.legend(handles=[Line2D([],[],color=colors[p],marker='*' if p==.1 else 'o',
                markersize=11 if p==.1 else 7,linestyle='none',label=f'λ={p:g}') for p,_ in points],
               loc='center',bbox_to_anchor=(.52,.795),ncol=6,frameon=False,fontsize=11)
    state=('通过' if gate['passed'] else '未通过') if zh else ('PASS' if gate['passed'] else 'FAIL')
    fig.text(.065,.16,(f"预设 λ=.1：节省 {primary['token_saving_percent']:.2f}% tokens；准确率变化 {primary['accuracy_change_pp']:+.2f} pp；新测试门槛：{state}"
        if zh else f"Prespecified λ=.1: {primary['token_saving_percent']:.2f}% token saving; {primary['accuracy_change_pp']:+.2f} pp accuracy; pilot gate: {state}"),fontsize=12)
    fig.text(.065,.095,('每题四次动作 rollout 先取均值；五个外层验证折。所有价格共享模型头。折线只连接观察点。' if zh else
        'Four action repeats averaged within question; five outer folds. Shared heads across prices. Lines join observed points.'),fontsize=10,color='#64748b')
    fig.text(.065,.045,('只计部署推理 tokens；数据采集与训练成本单列。开发数据不能证明总体优势；独立测试与误差区间另报。' if zh else
        'Deployment tokens only; collection/fitting cost reported separately. Development data do not establish population superiority.'),fontsize=10,color='#64748b')
    save_figure(fig,Path(output)/('crossfit-development-zh' if zh else 'crossfit-development'))
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True);parser.add_argument('--audit',required=True)
    parser.add_argument('--training',required=True,nargs='+')
    parser.add_argument('--output',required=True);parser.add_argument('--font-path');args=parser.parse_args()
    source=Path(args.input);report=json.loads(source.read_text());audit=json.loads(Path(args.audit).read_text())
    require(audit['status']=='passed' and audit['independent_test_outcomes_read'] is False and
            audit['questions']==report['questions'],'Need matching completed development audit')
    require(audit['artifact_sha256'][source.name]==digest(source),'CV report changed after audit')
    items,_,hashes=load_training(args.training)
    require(hashes==audit['input_sha256']==report['input_sha256'],'Fixed references use different training data')
    report['fixed_policy_points']=fixed_points(items)
    report['same_budget_gap_pp_vs_four_fixed_mixtures']={p:100*(r['accuracy']-
        mixture_accuracy(report['fixed_policy_points'],r['full_generated_tokens'])) for p,r in report['by_price'].items()}
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    render(report,output,args.font_path)
    (output/'development-analysis.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    reference=report['spending_gate']['outer_cv_primary']
    rows=[{'policy':f'Crossfit λ={p}','lambda':p,'accuracy_percent':100*r['accuracy'],
        'tokens_per_question':r['full_generated_tokens'],'saving_vs_continue_percent':r['token_saving_percent'],
        'accuracy_change_pp':r['accuracy_change_pp'],
        'gap_vs_fixed_mixture_pp':report['same_budget_gap_pp_vs_four_fixed_mixtures'][p]}
          for p,r in report['by_price'].items()]
    rows.extend({'policy':p['name'],'lambda':'','accuracy_percent':100*p['accuracy'],
        'tokens_per_question':p['mean_full_generated_tokens'],
        'saving_vs_continue_percent':100*(1-p['mean_full_generated_tokens']/reference['reference_tokens']),
        'accuracy_change_pp':100*(p['accuracy']-reference['reference_accuracy']),
        'gap_vs_fixed_mixture_pp':100*(p['accuracy']-mixture_accuracy(report['fixed_policy_points'],p['mean_full_generated_tokens']))}
          for p in report['fixed_policy_points'])
    with (output/'development-points.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=['role',*rows[0]],lineterminator='\n')
        writer.writeheader();writer.writerows({'role':'training-development-only',**r} for r in rows)
    (output/'figure-provenance.json').write_text(json.dumps({'role':'training-development-only',
        'independent_test_result':False,'cv_sha256':digest(source),'audit_sha256':digest(args.audit),
        'plot_source_sha256':digest(__file__),'questions':report['questions'],
        'note':__doc__},indent=2)+'\n')


if __name__=='__main__':main()
