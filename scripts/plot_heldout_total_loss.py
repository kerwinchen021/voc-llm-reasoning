"""Plot only measured frozen-study outcomes, with a fixed evaluation weight.

Original primary, supplementary and pooled cohorts remain separately labeled.
All 24 policies are retained. Connections join only the four fixed rules as
reading guides; they are not a within-policy compute-budget experiment. This
post-hoc view cannot establish a smooth U-shape or significant superiority.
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
from scripts.plot_gain_study import family
from scripts.plot_tradeoff_decisions import analyze,configure

FIXED=('STOP','VERIFY_ELSE_STOP','CONTINUE_ELSE_STOP','RESTART_ELSE_STOP')
LABELS=dict(zip(FIXED,('Stop','Verify','Continue','Restart')))
STYLES={'GainCost':('#2563eb','*','原VoC控制器：全部六个λ'),
        'Confidence':('#a16207','^','置信度控制'),
        'LegacyNewData':('#7c3aed','D','旧控制器：相同训练集'),
        'LegacyFrozen20':('#94a3b8','P','旧20题迁移控制器'),
        'SelfAssess':('#0d9488','s','LLM自评'),
        'Fixed':('#334155','X','固定规则')}


def observed_points(source):
    points=[]
    for row in source['points']:
        accuracy=row['accuracy'];tokens=row['generated_tokens']
        error=1-accuracy;computation=.1*tokens/1024
        points.append({'name':row['name'],'family':family(row['name']),
            'accuracy':accuracy,'generated_tokens':tokens,'evaluation_weight':.1,
            'error_loss':error,'weighted_computation_loss':computation,
            'total_loss':error+computation,'plotted_loss_pp_equivalent':100*(error+computation)})
    require(len(points)==24 and {r['name'] for r in points if r['family']=='Fixed'}==set(FIXED),
            'Need all24 original frozen policies, including all four fixed rules')
    return sorted(points,key=lambda r:(r['generated_tokens'],r['name']))


def render(source,points,output,font_path):
    configure('zh',font_path)
    role={'primary':'原50题独立主评测','supplementary':'原100题补充评测',
          'pooled-supplementary':'原150题补充合并'}[source['role']]
    best=min(points,key=lambda p:p['total_loss']);primary=next(p for p in points if p['name']=='VoC_GainCost_lambda_0.1')
    fig=plt.figure(figsize=(13.6,8.4));ax=fig.add_axes([.085,.27,.58,.45])
    fig.text(.065,.95,'真实实验采样：推理成本与综合损失',fontsize=22)
    fig.text(.065,.895,f"{role} · 冻结Qwen3-0.6B · 全部24策略 · 每合法动作2次rollout",
             fontsize=12,color='#1e40af',bbox={'facecolor':'#eff6ff','edgecolor':'#93c5fd','pad':7})
    fig.text(.065,.84,'J = (1 − 准确率) + 0.1 × 完整生成 tokens / 1024；所有点用同一权重，越低越好',fontsize=12)
    fixed={p['name']:p for p in points if p['name'] in FIXED}
    ax.plot([fixed[a]['generated_tokens'] for a in FIXED],
            [fixed[a]['plotted_loss_pp_equivalent'] for a in FIXED],
            '--',color='#94a3b8',lw=1.4,alpha=.8,zorder=1)
    for group,(color,marker,_) in STYLES.items():
        rows=[p for p in points if p['family']==group]
        ax.scatter([p['generated_tokens'] for p in rows],[p['plotted_loss_pp_equivalent'] for p in rows],
                   s=135 if group=='GainCost' else 65,color=color,marker=marker,
                   alpha=.9,zorder=5 if group=='Fixed' else 4)
    ax.scatter(best['generated_tokens'],best['plotted_loss_pp_equivalent'],s=235,
               facecolors='none',edgecolors='#059669',lw=1.8,zorder=7)
    offsets={'STOP':(-10,18),'VERIFY_ELSE_STOP':(9,-27),
             'CONTINUE_ELSE_STOP':(-10,15),'RESTART_ELSE_STOP':(-10,-26)}
    for name,row in fixed.items():
        ax.annotate(LABELS[name],(row['generated_tokens'],row['plotted_loss_pp_equivalent']),
                    xytext=offsets[name],textcoords='offset points',
                    ha='right' if name!='VERIFY_ELSE_STOP' else 'left',fontsize=10,color='#334155')
    xs=[p['generated_tokens'] for p in points];ys=[p['plotted_loss_pp_equivalent'] for p in points]
    ax.set(xlabel='每题完整生成 tokens（实测推理成本代理）',
           ylabel='综合损失 × 100（越低越好）',
           xlim=(min(xs)-28,max(xs)+28),ylim=(min(ys)-.9,max(ys)+.9))
    ax.grid(alpha=.23);ax.set_axisbelow(True)
    fig.legend(handles=[Line2D([],[],color=c,marker=m,linestyle='none',markersize=10,label=l)
                        for c,m,l in STYLES.values()],loc='center',bbox_to_anchor=(.48,.775),
               ncol=3,frameon=False,fontsize=10)
    for i,name in enumerate(FIXED):
        row=fixed[name];y=.715-i*.12
        fig.text(.72,y,LABELS[name],fontsize=14,color='#334155')
        fig.text(.72,y-.038,f"{row['generated_tokens']:.1f} tokens · {row['accuracy']:.2%}",fontsize=12)
        fig.text(.72,y-.075,f"综合损失 {100*row['total_loss']:.3f}",fontsize=12)
    best_label=LABELS.get(best['name'],best['name'].replace('VoC_GainCost_lambda_','VoC λ='))
    fig.text(.065,.18,f"最低样本均值：{best_label}；预设VoC λ=.1的综合损失：{100*primary['total_loss']:.3f}。",fontsize=12,color='#047857')
    fig.text(.065,.12,'全部数据点原样保留；重合点不抖动。虚线仅连接四种固定规则，不是同一策略增加预算的响应曲线。',fontsize=10,color='#475569')
    fig.text(.065,.075,'事后解释视图，只显示均值，区间另见原评测图；不作U形拟合，不把最低样本均值当作显著优势。',fontsize=10,color='#64748b')
    fig.text(.065,.03,'训练、主要终点与冻结策略未改变；本图使用原GainCost独立评测，新Crossfit模型仍只有训练侧验证。',fontsize=10,color='#64748b')
    save_figure(fig,output/'measured-heldout-loss-zh');plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison',required=True);parser.add_argument('--analysis',required=True)
    parser.add_argument('--registered-registry',default='artifacts/gain-study-20261109/run/frozen_policy_registry.json')
    parser.add_argument('--output',required=True);parser.add_argument('--font-path',required=True);args=parser.parse_args()
    registry=json.loads(Path(args.registered_registry).read_text())
    require(registry['primary_penalty']==.1,'Registered evaluation price changed')
    source=analyze(args.comparison,args.analysis)
    require(source['role'] in ('primary','supplementary','pooled-supplementary'),'Wrong cohort role')
    require(source['questions']=={'primary':50,'supplementary':100,'pooled-supplementary':150}[source['role']],
            'Unexpected original cohort size')
    points=observed_points(source);output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    render(source,points,output,args.font_path)
    report={'role':source['role'],'questions':source['questions'],'view_role':'post-hoc measured-outcome explanation',
        'new_experiment':False,'training_cv':False,'conceptual_or_synthetic_data':False,
        'evaluation_weight':.1,'weight_selected_for_shape':False,'points':points,
        'observed_best':min(points,key=lambda p:p['total_loss'])['name'],
        'raw_input_sha256':source['input_sha256'],'audited_analysis_sha256':digest(args.analysis),
        'registered_registry_sha256':digest(args.registered_registry),
        'plot_source_sha256':digest(__file__),'note':__doc__}
    (output/'measured-heldout-loss.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    with (output/'measured-heldout-loss.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(points[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(points)
    print(json.dumps({'role':source['role'],'questions':source['questions'],'policies':len(points),
                      'observed_best':report['observed_best']}))


if __name__=='__main__':main()
