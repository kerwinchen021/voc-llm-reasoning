"""Separate a synthetic U-shaped explanation from observed development losses.

The observed view uses one fixed evaluation weight, the registered primary
penalty, for every candidate. Controller mode prices are not evaluation weights.
All six Crossfit modes and four fixed rules remain visible, including dominated
rules. Cost-ordered point connections are reading guides, not a fitted response
to increasing a single policy's budget. No smoothing or new outcomes are used.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.audit_compare_study import digest,require
from scripts.plot_comparison import save_figure
from scripts.plot_crossfit_development import fixed_points
from scripts.plot_tradeoff_decisions import configure
from voc_controller.train_gain import load_training


def scalarized_points(report,fixed,evaluation_weight):
    require(type(evaluation_weight) in (int,float) and math.isfinite(evaluation_weight)
            and evaluation_weight>=0,'Need one finite nonnegative evaluation weight')
    points=[{'name':f'Crossfit λ={price}','family':'Crossfit','controller_lambda':float(price),
             'accuracy':r['accuracy'],'generated_tokens':r['full_generated_tokens']}
            for price,r in report['by_price'].items()]
    points.extend({'name':r['name'],'family':'Fixed','controller_lambda':None,
                   'accuracy':r['accuracy'],'generated_tokens':r['mean_full_generated_tokens']} for r in fixed)
    for row in points:
        a,c=row['accuracy'],row['generated_tokens']
        require(math.isfinite(a) and 0<=a<=1 and math.isfinite(c) and c>=0,
                'Need valid accuracy and nonnegative measured token cost')
        row.update(evaluation_weight=evaluation_weight,error_loss=1-a,
                   weighted_computation_loss=evaluation_weight*c/1024)
        row['total_loss']=row['error_loss']+row['weighted_computation_loss']
        row['plotted_loss_pp_equivalent']=100*row['total_loss']
    return sorted(points,key=lambda r:(r['generated_tokens'],r['name']))


def observed_figure(report,points,output,font_path):
    configure('zh',font_path)
    weight=points[0]['evaluation_weight'];best=min(points,key=lambda r:r['total_loss'])
    fig=plt.figure(figsize=(13.3,7.8));ax=fig.add_axes([.085,.27,.57,.48])
    fig.text(.065,.94,'用综合损失看取舍：同时计算答错与计算开销',fontsize=21)
    fig.text(.065,.875,f"200题训练侧嵌套验证 · 所有候选使用同一权重 α={weight:g} · 非独立测试结果",
             fontsize=12,color='#b45309',bbox={'facecolor':'#fffbeb','edgecolor':'#fcd34d','pad':7})
    fig.text(.065,.81,'综合损失 J = (1 − 准确率) + α × 完整生成 tokens / 1024；越低越好',fontsize=13)
    xs=[r['generated_tokens'] for r in points];ys=[r['plotted_loss_pp_equivalent'] for r in points]
    ax.plot(xs,ys,'--',color='#cbd5e1',lw=1.4,label='按成本连接全部10点，仅辅助阅读')
    ours=[r for r in points if r['family']=='Crossfit'];fixed=[r for r in points if r['family']=='Fixed']
    ax.scatter([r['generated_tokens'] for r in ours],[r['plotted_loss_pp_equivalent'] for r in ours],
               color='#2563eb',s=58,label='Crossfit：全部六个价格点',zorder=5)
    ax.scatter([r['generated_tokens'] for r in fixed],[r['plotted_loss_pp_equivalent'] for r in fixed],
               color='#475569',marker='X',s=90,label='固定规则：全部四个点',zorder=5)
    ax.scatter(best['generated_tokens'],best['plotted_loss_pp_equivalent'],s=270,marker='*',
               color='#059669',edgecolor='white',linewidth=.7,zorder=7)
    labels={'STOP':('Stop',(-5,18),'left'),'VERIFY':('Verify',(-8,-25),'right'),
            'CONTINUE':('Continue：观测最低' if best['name']=='CONTINUE' else 'Continue',(0,-35),'center'),
            'RESTART':('Restart',(-8,18),'right')}
    for row in fixed:
        label,offset,alignment=labels[row['name']]
        ax.annotate(label,(row['generated_tokens'],row['plotted_loss_pp_equivalent']),
                    xytext=offset,textcoords='offset points',ha=alignment,fontsize=11,
                    color='#047857' if row['name']==best['name'] else '#475569')
    ax.set(xlabel='每题完整生成 tokens（推理成本代理）',
           ylabel='综合损失 × 100（百分点等价单位；越低越好）',
           xlim=(min(xs)-25,max(xs)+25),ylim=(min(ys)-.9,max(ys)+.9))
    ax.grid(alpha=.25);ax.set_axisbelow(True);ax.legend(loc='upper center',fontsize=9,framealpha=.93)
    for i,name in enumerate(('STOP','CONTINUE','RESTART')):
        row=next(r for r in fixed if r['name']==name);y=.73-i*.15
        fig.text(.71,y,name.title(),fontsize=15,color='#059669' if name==best['name'] else '#334155')
        fig.text(.71,y-.045,f"{row['generated_tokens']:.0f} tokens  ·  {row['accuracy']:.3%}",fontsize=13)
        fig.text(.71,y-.085,f"综合损失 {100*row['total_loss']:.3f}",fontsize=13,fontweight='bold')
    note=('最低点是固定 Continue，\n尚未证明 VoC 超过基线。' if best['name']=='CONTINUE' else
          f"观测最低：{best['name']}\n仅是当前候选的均值排序。")
    fig.text(.71,.24,note,fontsize=12,color='#047857',linespacing=1.65)
    fig.text(.065,.16,'真实点保留局部起伏，不做 U 形拟合。右侧上升点是固定 Restart，不是同一策略增加预算的实验。',
             fontsize=10,color='#475569')
    fig.text(.065,.105,'只比较这10个候选的观测均值，不能据此确定连续最优预算；不表示计算越多必然更差。',
             fontsize=10,color='#64748b')
    fig.text(.065,.05,'事后解释视图；评估权重沿用预设主权重。原始成本—准确率前沿、失败门槛和未用测试题均保留。',
             fontsize=10,color='#64748b')
    save_figure(fig,output/'observed-total-loss-zh');plt.close(fig)


def concept_figure(output,font_path):
    configure('zh',font_path)
    cost=np.linspace(.15,6,400);error=.45/(cost+.35);penalty=.12*cost;total=error+penalty
    minimum=math.sqrt(.45/.12)-.35;minimum_loss=.45/(minimum+.35)+.12*minimum
    fig,ax=plt.subplots(figsize=(12.3,7.4));fig.subplots_adjust(left=.1,right=.95,bottom=.22,top=.76)
    fig.text(.07,.94,'U 形取舍的含义：找到适当的计算投入',fontsize=22)
    fig.text(.07,.865,'概念示意 · 人工函数 · 不是实验数据，不代表任何模型效果',fontsize=13,
             color='#b45309',bbox={'facecolor':'#fffbeb','edgecolor':'#fcd34d','pad':8})
    ax.plot(cost,error,color='#2563eb',lw=2.2,label='答错的损失 E(C)：示例中随计算下降')
    ax.plot(cost,penalty,color='#ea580c',lw=2.2,label='计算的代价 αC：随投入上升')
    ax.plot(cost,total,color='#7c3aed',lw=3.5,label='综合损失 E(C) + αC：示例呈 U 形')
    ax.scatter(minimum,minimum_loss,s=240,marker='*',color='#7c3aed',edgecolor='white',zorder=5)
    ax.axvline(minimum,color='#a78bfa',lw=1.1,ls='--')
    ax.annotate('示例折中点',(minimum,minimum_loss),xytext=(35,40),textcoords='offset points',
                fontsize=13,color='#6d28d9',arrowprops={'arrowstyle':'->','color':'#7c3aed'})
    ax.set(xlabel='归一化推理投入 C（任意单位）',ylabel='损失 / 代价（任意单位；越低越好）',
           xlim=(.15,6),ylim=(0,1.02));ax.grid(alpha=.23);ax.legend(loc='upper right',fontsize=11)
    fig.text(.07,.12,'示例函数：E(C)=0.45/(C+0.35)，αC=0.12C。U 形取决于误差如何随计算变化及成本权重。',
             fontsize=11,color='#475569')
    fig.text(.07,.055,'准确率—成本曲线不必呈 U 形；这张图解释目标函数，不能用作实验结果或优胜证据。',
             fontsize=11,color='#64748b')
    save_figure(fig,output/'u-shape-concept-zh');plt.close(fig)
    return {'synthetic':True,'not_experiment':True,'error_function':'0.45/(C+0.35)',
            'cost_function':'0.12*C','C_range':[.15,6.], 'units':'arbitrary',
            'analytic_minimum_C':minimum,'analytic_minimum_loss':minimum_loss}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True);parser.add_argument('--audit',required=True)
    parser.add_argument('--training',required=True,nargs='+');parser.add_argument('--output',required=True)
    parser.add_argument('--font-path',required=True)
    parser.add_argument('--include-concept',action='store_true',help='Also export the explicitly synthetic historical explanation')
    args=parser.parse_args()
    source=Path(args.input);report=json.loads(source.read_text());audit=json.loads(Path(args.audit).read_text())
    require(audit['status']=='passed' and audit['independent_test_outcomes_read'] is False and
            audit['questions']==report['questions']==200,'Need the audited development pool')
    require(audit['artifact_sha256'][source.name]==digest(source),'CV report changed after audit')
    items,_,hashes=load_training(args.training)
    require(hashes==audit['input_sha256']==report['input_sha256'],'Different development sources')
    require(report['primary_penalty']==.1,'Registered primary evaluation price changed')
    points=scalarized_points(report,fixed_points(items),report['primary_penalty'])
    require(len(points)==10,'Expected all six modes and all four fixed rules')
    destination=Path(args.output);destination.mkdir(parents=True,exist_ok=False)
    observed_figure(report,points,destination,args.font_path)
    result={'role':'post-hoc-training-development-explanation','independent_test_result':False,
        'questions':200,'formula':'J = (1 - accuracy) + evaluation_weight * generated_tokens / 1024',
        'evaluation_weight':report['primary_penalty'],'weight_selected_for_shape':False,
        'points':points,'observed_best':min(points,key=lambda r:r['total_loss'])['name'],
        'interpretation':__doc__,'cv_sha256':digest(source),'audit_sha256':digest(args.audit),
        'input_sha256':hashes,'plot_source_sha256':digest(__file__)}
    (destination/'observed-total-loss.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    with (destination/'observed-total-loss.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(points[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(points)
    if args.include_concept:
        concept=concept_figure(destination,args.font_path)
        (destination/'concept-only.json').write_text(json.dumps(concept,indent=2)+'\n')
    print(json.dumps({'points':len(points),'evaluation_weight':report['primary_penalty'],
                      'observed_best':result['observed_best'],'GPU_used':False}))


if __name__=='__main__':main()
