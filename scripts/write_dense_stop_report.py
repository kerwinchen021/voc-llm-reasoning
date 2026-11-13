"""Render the three comparisons directly from audited results, keeping failures."""
from pathlib import Path
import argparse,json
from scripts.audit_compare_study import require

NAMES={'full_generated_tokens':'完整生成 tokens / 题','gpu_usd_per_query':'GPU 美元 / 千题','request_latency_mean_seconds':'平均响应秒 / 题'}


def number(value,digits=2):
    return '不可达' if value is None else f'{value:,.{digits}f}'


def uncertainty(record):
    ci=record['bootstrap_95']
    if ci is None:return f"无无条件区间；可达重采样 {100*record['feasible_resample_fraction']:.1f}%"
    return f'[{ci[0]:+.2f}, {ci[1]:+.2f}]'


def resources(value,metric):
    return number(None if value is None else value*(1000 if metric=='gpu_usd_per_query' else 1),3 if metric=='gpu_usd_per_query' else 2)


def render(public,output):
    public,output=Path(public),Path(output)
    a=json.loads((public/'analysis/ANALYSIS.json').read_text());audit=json.loads((public/'AUDIT.json').read_text())
    require(a['status']=='complete' and audit['status']=='passed','Require complete audited measurements')
    refit=json.loads((public/'FIT_REPRODUCTION.json').read_text());require(refit['status']=='passed','Require CPU training reproduction')
    locked=json.loads((public/'run/model/PRIMARY_LOCK.json').read_text());byid={p['configuration_id']:p for p in a['points']}
    contrast=a['primary_direct_contrast'];p=byid[contrast['candidate']];b=byid[contrast['baseline']]
    short=lambda x:x.split('::')[-1]
    lines=[f"# Dense Stop：{a['questions']} 道新题、35 个实测配置",'',
        f"新拟合问题128道，每个有效动作4次同前缀配对采样；另32道官方训练集问题用于资源校准。回答模型固定为Qwen3-0.6B，单张新加坡L4，batch=8。最终{a['questions']}道官方test问题与以往实验题目按ID及归一化题文排重；每个配置每题只执行一次正式服务请求。",'',
        f"主设置在新测试结果打开前按训练OOF锁定：`{locked['head_kind']}`，token price `{locked['primary_price']}`。训练侧工程门槛是否通过：**{'是' if locked['engineering_gate_passed'] else '否'}**；主设置不按本次测试成绩重选。",'',
        '## 预先锁定的主设置与 Fixed512', '',
        '| 指标 | VoC 主设置 | Fixed512 | 差值或节省 | 配对块 bootstrap 95% 区间 |',
        '|---|---:|---:|---:|---|',
        f"| 准确率 | {100*p['accuracy']:.2f}% | {100*b['accuracy']:.2f}% | {contrast['accuracy_difference_pp']:+.2f} pp | {uncertainty(contrast['accuracy_difference_pp_interval'])} |"]
    for metric,key in [('full_generated_tokens','token_saving_percent'),('gpu_usd_per_query','gpu_dollar_saving_percent'),('request_latency_mean_seconds','latency_saving_percent')]:
        lines.append(f"| {NAMES[metric]} | {resources(p[metric],metric)} | {resources(b[metric],metric)} | {contrast[key]:+.2f}% | {uncertainty(contrast[key+'_interval'])} |")
    exploratory=json.loads((public/'analysis/EXPLORATORY_CONTRASTS.json').read_text())
    selected=next(r for r in exploratory['contrasts'] if r['candidate'].endswith('::DenseStop_joint_price_0.12_batch_8'))
    lines+=['',
        '**主实验结论：**主设置少答对2题，不能将节省解释为同准确率改进。', '',
        '## 探索性候选：联合控制 price 0.12', '',
        f"完整网格中，这一配置与Fixed512均答对{selected['candidate_correct']}/{selected['questions']}题；相对Fixed512少用**{selected['token_saving_percent']:.2f}% tokens、{selected['latency_saving_percent']:.2f}%响应时间、{selected['gpu_dollar_saving_percent']:.2f}% GPU美元**。它纠正{selected['question_paired_corrections']}道Fixed512错误，同时损失{selected['question_paired_harms']}道Fixed512原先正确的题。", '',
        f"准确率差的配对95%区间为{uncertainty(selected['accuracy_difference_pp_interval'])}pp；tokens节省区间{uncertainty(selected['token_saving_percent_interval'])}%，时间节省{uncertainty(selected['latency_saving_percent_interval'])}%，GPU美元节省{uncertainty(selected['gpu_dollar_saving_percent_interval'])}%。这些区间没有对事后选择进行多重比较校正。样本正确数相同不证明总体等效，也不改变预先锁定的主设置。全部20个候选对Fixed512的对比均保存在[JSON](../"+public.as_posix()+"/analysis/EXPLORATORY_CONTRASTS.json)与[CSV](../"+public.as_posix()+"/analysis/EXPLORATORY_CONTRASTS.csv)。", '']
    lines+=['',
        '**Fixed512 的含义：**所有策略先生成最多256个思考token；Fixed512再追加最多512个思考token，之后有独立最多4096个回答token。表中tokens完整计入前缀、追加推理和最终回答，绝不是只数512这个限额。输入prefill与控制器工作通过实测时间/账本另计。', '',
        '以下三实验比较完整20个新VoC配置与全部15个对照的样本前沿。线段表示不依赖题目答案的整批随机混合策略；不等于又执行了中间配置。它们是探索性结果；主设置的直接比较见上表。正节省表示VoC更省，正pp表示VoC准确率更高。', '',
        '## ① 相同样本准确率，需要多少资源', '',
        '| 目标准确率 | 资源 | VoC | 全部对照前沿 | 节省 | 95% 区间 / 可达性 |',
        '|---|---|---:|---:|---:|---|']
    for r in a['equal_accuracy']:
        m=r['metric'];saving='不可达' if r['saving_percent'] is None else f"{r['saving_percent']:+.2f}%"
        lines.append(f"| {100*r['target_accuracy']:.0f}% | {NAMES[m]} | {resources(r['voc_resource'],m)} | {resources(r['baseline_resource'],m)} | {saving} | {uncertainty(r['saving_percent_interval'])} |")
    lines+=['', '![同准确率资源需求](../'+public.as_posix()+'/figures/01-equal-accuracy.png)', '',
        '## ② 相同资源预算，准确率高多少', '',
        '| 预算来自 | 限制 | VoC 准确率 | 对照前沿准确率 | 差值 | 95% 区间 / 可达性 |',
        '|---|---|---:|---:|---:|---|']
    for r in a['equal_budget']:
        m=r['metric'];gap='不可达' if r['advantage_pp'] is None else f"{r['advantage_pp']:+.2f} pp"
        lines.append(f"| {short(r['cap_reference'])} | {NAMES[m]} ≤ {resources(r['resource_cap'],m)} | {number(None if r['voc_accuracy'] is None else 100*r['voc_accuracy'])}% | {number(None if r['baseline_accuracy'] is None else 100*r['baseline_accuracy'])}% | {gap} | {uncertainty(r['advantage_pp_interval'])} |")
    lines+=['', '![同资源预算准确率](../'+public.as_posix()+'/figures/02-equal-resources.png)', '',
        '## ③ 两个资源同时变化，以及实测费用等高线', '',
        '| 预算来自 | 两个同时成立的上限 | VoC 准确率 | 对照前沿准确率 | 差值 | 95% 区间 / 可达性 |',
        '|---|---|---:|---:|---:|---|']
    for r in a['joint_budget']:
        caps='；'.join(NAMES[m]+' ≤ '+resources(v,m) for m,v in zip(r['metrics'],r['resource_caps']))
        gap='不可达' if r['advantage_pp'] is None else f"{r['advantage_pp']:+.2f} pp"
        lines.append(f"| {short(r['cap_reference'])} | {caps} | {number(None if r['voc_accuracy'] is None else 100*r['voc_accuracy'])}% | {number(None if r['baseline_accuracy'] is None else 100*r['baseline_accuracy'])}% | {gap} | {uncertainty(r['advantage_pp_interval'])} |")
    lines+=['', '![实测费用支持域内等高线](../'+public.as_posix()+'/figures/03-measured-cost-support.png)', '',
        '蓝色线由35个实测配置的GPU成本在观测坐标凸包内做分片线性插值，不引入偏好损失、不外推。相同tokens/准确率坐标仅在构造费用面时取实测最低费用；全部原始点仍展示。红线包含所有策略的样本token/准确率前沿，可能经过baseline。红线与蓝线的交叉本身不是最优性证明；最优含义是在给定资源约束下没有更好的已测样本策略。', '',
        '另外提供各受控配置组的有界曲线拟合及留配置误差，单一backbone的结果不构成跨模型通用比例定律。拟合值不参与以上收益计算。', '',
        '![受控配置组曲线](../'+public.as_posix()+'/curve-fits/04-descriptive-token-curves.png)', '',
        '## batch=8：tokens、平均响应和整批完成时间', '',
        '联合price0.12相比Fixed512少21.08% tokens和20.16%平均响应时间，但整批墙钟仅从28.44降到27.13秒（4.62%）。整批墙钟减平均响应的差从6.01升到9.22秒；编码器与决策平均共0.264秒/批。该差额是同一账本的描述性分解，不能直接归因于padding、调度或假想的实现改进。所有开销已计入，不能将逐题时间之和误当GPU分配时间。', '',
        '![批次物理时钟分解](../'+public.as_posix()+'/batch-clocks/05-batch-clock-breakdown.png)', '',
        '[全部35配置批次时钟CSV](../'+public.as_posix()+'/batch-clocks/batch-clocks.csv)', '',
        '## 复核与解释范围', '',
        f"- 训练{audit['training']['graded_requests']}次请求、校准{audit['calibration']['requests']}次、计时{audit['timing']['requests']}次、正式新题{audit['test']['requests']}次的官方评分、完整token账本、部署选择和物理批次时钟已重算。所有对照、失败点和不同的在线前缀均保留，未丢弃问题。",
        f"- CPU从保存的训练特征重新拟合{refit['json_artifacts_compared']}份模型/OOF/选择等JSON，最大数值差{refit['maximum_numeric_difference']:.3g}；未再次运行GPU编码器forward。资源校准的接受/拒绝也已单独复算。",
        f"- 对{a['blocks']}个共同8题块进行{a['bootstrap_draws']:,}次配对重采样；任何一次不可达就不将剩余可达抽样的区间写成无条件95%区间。前沿是有限样本估计，准确率相等不能直接解释为总体等效。",
        '- 对照包括9个固定预算、3个共享新头的置信度停止、1个平均收益控制、旧Advantage控制器与1个仅优化准确率的新头。尚未实现proposal两篇论文的忠实复现，因此不能据此声称胜过这两篇论文。',
        '- 服务一致性另行检查：联合price0.12与Fixed512的64题中，63题前缀完全一致，26题动作一致；其中1题在相同前缀、动作、声明seed下仍出现不同对错。因此“4题由错变对、4题由对变错”是同题服务结果差异，不能全部解释为动作改变的因果效果。没有剔除不同前缀或不利输出，也没有指定未经测量的底层原因。详见[SERVING_AGREEMENT.json](../'+public.as_posix()+'/SERVING_AGREEMENT.json)。',
        '- batch=8资源预测也保留实际误差：联合price0.12的批次墙钟平均低估5.74%，平均响应低估1.25%；主设置批次墙钟高估4.04%，响应高估0.71%。控制器按预测选择动作，不构成实际费用硬约束。进一步训练独立学习纠错/误伤条件概率，并在新的训练题校准后才评测；不使用本批测试结果重新拟合。详见[FORECAST_CHECK.json](../'+public.as_posix()+'/FORECAST_CHECK.json)。',
        f"- 图中GPU美元是活动批次GPU秒按经核验的L4目录单价折算（{audit['price']['gpu_usd_per_hour']:.7f}美元/时），不是Google账单。模型加载、空闲、存储和本轮全部训练费用由独立阶段总账记录。", '',
        f"原始结果、全部35点CSV、区间、模型、复核和图均位于[`{public.as_posix()}`](../{public.as_posix()})。", '']
    output.write_text('\n'.join(lines));return output


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('public','output'):p.add_argument('--'+k,required=True)
    a=p.parse_args();print(render(a.public,a.output))
