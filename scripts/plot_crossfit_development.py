"""Plot audited nested-CV inference exchanges, explicitly as development data.

No independent test performance or comparison between different training-pool
sizes is inferred. Token costs include the prefix once. Full training-data
collection and CPU fitting costs belong to the separate experiment ledger.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from scripts.audit_compare_study import digest,require
from scripts.plot_comparison import save_figure
from scripts.plot_tradeoff_decisions import configure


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
    xmin=min(-3,min(r['token_saving_percent'] for _,r in points)-4)
    xmax=max(10,max(r['token_saving_percent'] for _,r in points)+6)
    ymin=min(-3,min(r['accuracy_change_pp'] for _,r in points)-1)
    ymax=max(1,max(r['accuracy_change_pp'] for _,r in points)+1)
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
    parser.add_argument('--output',required=True);parser.add_argument('--font-path');args=parser.parse_args()
    source=Path(args.input);report=json.loads(source.read_text());audit=json.loads(Path(args.audit).read_text())
    require(audit['status']=='passed' and audit['independent_test_outcomes_read'] is False and
            audit['questions']==report['questions'],'Need matching completed development audit')
    require(audit['artifact_sha256'][source.name]==digest(source),'CV report changed after audit')
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    render(report,output,args.font_path)
    (output/'figure-provenance.json').write_text(json.dumps({'role':'training-development-only',
        'independent_test_result':False,'cv_sha256':digest(source),'audit_sha256':digest(args.audit),
        'plot_source_sha256':digest(__file__),'questions':report['questions'],
        'note':__doc__},indent=2)+'\n')


if __name__=='__main__':main()
