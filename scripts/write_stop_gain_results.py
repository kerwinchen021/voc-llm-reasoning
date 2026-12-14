"""Export every operating point and scoped results without manual transcription."""
import csv
import json
from pathlib import Path

from scripts.advantage_head import budget_accuracy
from scripts.audit_compare_study import digest, require
from scripts.stop_gain_lora import ART
from scripts.validate_stop_gain_development import minimum_tokens


def write_results():
    report = json.loads((ART/'DEVELOPMENT_REPORT.json').read_text())
    require(json.loads((ART/'DEVELOPMENT_VALIDATION.json').read_text())['status'] == 'passed', 'Validate results first')
    audit = json.loads((ART/'TRAINING_AUDIT.json').read_text())
    closed = json.loads((ART/'FINAL_ALLOCATION.json').read_text())
    prior = json.loads(Path('artifacts/transition-gain-development-20261112/NOISE_DIAGNOSTICS.json').read_text())['value_metrics']
    positive = [point for point in report['operating_points'] if point['price'] > 0]
    reference = report['reference']; baseline = report['baseline']
    cap = reference['mc_full_generated_tokens']; quality = reference['mc_accuracy']
    new_accuracy = budget_accuracy([p['mc_full_generated_tokens'] for p in positive], [p['mc_accuracy'] for p in positive], cap)
    base_accuracy = budget_accuracy([p['mc_full_generated_tokens'] for p in baseline], [p['mc_accuracy'] for p in baseline], cap)
    target_rows = []
    for target in (.75, quality, .80, .825):
        new_tokens = minimum_tokens(positive, target); old_tokens = minimum_tokens(baseline, target)
        saving = None if new_tokens is None or old_tokens is None else 100*(1-new_tokens/old_tokens)
        target_rows.append(dict(target_mc_accuracy=target, new_min_tokens=new_tokens,
            control_min_tokens=old_tokens, token_saving_percent=saving))
    rows = []
    for point in report['operating_points']:
        actions = point['actions']
        rows.append(dict(price=point['price'], mc_accuracy_percent=100*point['mc_accuracy'],
            mc_full_generated_tokens=point['mc_full_generated_tokens'],
            accuracy_difference_vs_fixed512_pp=100*(point['mc_accuracy']-quality),
            token_saving_vs_fixed512_percent=100*(1-point['mc_full_generated_tokens']/cap),
            **{action+'_count': actions.count(action) for action in ('STOP', 'CONTINUE128', 'CONTINUE512', 'CONTINUE1536', 'RESTART512')}))
    with (ART/'operating-points.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    with (ART/'equal-accuracy-tokens.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(target_rows[0])); writer.writeheader(); writer.writerows(target_rows)
    diagnostics = report['value_diagnostics']
    generalization = json.loads((ART/'GENERALIZATION_DIAGNOSTICS.json').read_text())
    fitting = generalization['metrics']['final_in_sample_only']
    metrics = dict(source_sha256=digest(__file__), development_report_sha256=digest(ART/'DEVELOPMENT_REPORT.json'),
        development_only=True, equal_quality=target_rows,
        same_fixed512_tokens=dict(token_cap=cap,
            new_mc_accuracy=float(new_accuracy) if new_accuracy == new_accuracy else None,
            control_mc_accuracy=float(base_accuracy), advantage_pp=report['fixed512_token_cap_accuracy_advantage_pp']),
        engineering_gate_passed=report['engineering_gate_passed'], new_serving_dollars_or_time_measured=False,
        files={name: digest(ART/name) for name in ('operating-points.csv', 'equal-accuracy-tokens.csv')})
    (ART/'RESULT_TABLES.json').write_text(json.dumps(metrics, indent=2, allow_nan=False)+'\n')
    fixed = prior['Original state head']; mean = prior['Mean-only OOF diagnostic']
    decision = '通过训练侧工程门槛；仍不得部署或宣称独立优势' if report['engineering_gate_passed'] else '未通过训练侧工程门槛，不部署'
    gap = report['fixed512_token_cap_accuracy_advantage_pp']
    gap_text = '不可达' if gap is None else f'{gap:+.3f}pp'
    pending_path = ART/'CLEANUP_PENDING_APPROVAL.json'
    pending = json.loads(pending_path.read_text()) if pending_path.exists() else {}
    if (ART/'CLEANUP_VERIFIED.json').exists():
        cleanup = '本轮临时VM、启动盘和镜像已验证删除；原始两台VM和磁盘保留。'
    elif pending.get('status') == 'authorized_awaiting_cloud_reauthentication':
        cleanup = '用户已明确授权删除本轮三个临时资源；Google Cloud命令行登录过期，删除尚未执行。浏览器工具当前被工作设置禁用，需刷新现有Google登录后继续。无需再次请求删除许可。[已授权清理状态](../artifacts/stop-gain-lora-20261112/CLEANUP_PENDING_APPROVAL.json)。原始两台VM和磁盘保留，保留的存储仍有费用。'
    elif pending:
        cleanup = '本轮GPU已停止，临时VM、100GB启动盘和镜像尚保留；自动审批要求针对这三个新资源的具体授权，[清理待批准记录](../artifacts/stop-gain-lora-20261112/CLEANUP_PENDING_APPROVAL.json)。原始两台VM和磁盘保留，保留的存储仍有费用。'
    else:
        cleanup = '临时资源清理状态以本阶段元数据为准，原始两台VM和磁盘保留。'
    text = f'''# STOP收益LoRA再训练结果

2026-11-12。**{decision}。** 本阶段实际完成一次新加坡L4训练。回答LLM仍冻结，只更新独立控制器的1,216,850个LoRA/头参数。复用已有640道旧拟合题及A64阶段256道拟合题缓存，没有新增答案生成；四个832题训练/64题留出的模型及最终896题模型全部完成4epochs。实际执行源`{audit['source_commit']}`。

## 训练侧结果

| 指标 | 原冻结收益头 | 均值OOF诊断 | 新STOP收益LoRA |
| --- | ---: | ---: | ---: |
| 收益MSE | {fixed['gain_mse']:.6f} | {mean['gain_mse']:.6f} | {diagnostics['gain_mse']:.6f} |
| 不同观测结果动作对的排序正确率 | {100*fixed['unequal_outcome_action_pair_ranking_accuracy']:.2f}% | {100*mean['unequal_outcome_action_pair_ranking_accuracy']:.2f}% | {100*diagnostics['unequal_outcome_action_pair_ranking_accuracy']:.2f}% |

排序基于565个不相互独立的无序动作对；两次MC观测噪声仍在。这些是训练问题的交叉验证诊断，不能解释为新独立测试准确率。

同一256题上，最终模型见过标签后的排序达到{100*fitting['unequal_outcome_action_pair_ranking_accuracy']:.2f}%，留出预测只有{100*diagnostics['unequal_outcome_action_pair_ranking_accuracy']:.2f}%；收益MSE分别为{fitting['gain_mse']:.6f}和{diagnostics['gain_mse']:.6f}。这是明显的拟合与泛化落差。最终模型和各fold的样本数/seed不同，该诊断不能单独证明标签噪声是唯一原因，拟合成绩更不能用于宣称策略优势。[完整诊断](../artifacts/stop-gain-lora-20261112/GENERALIZATION_DIAGNOSTICS.json)。

同Fixed512的{cap:.2f}完整token上限，新策略家族相对完整312点开发对照前沿为**{gap_text}**。门槛仍为同token至少+2pp，或质量不低于Fixed512训练MC准确率并同质量至少省5% tokens。此前32个CPU设置、同新head置信度控制、零price控制均保留；没有删去更强的对照。

| price | MC准确率 | 完整tokens | 对Fixed512准确率差 | 对Fixed512 token节省 |
| --- | ---: | ---: | ---: | ---: |
'''
    for row in rows:
        text += f"| {row['price']:g} | {row['mc_accuracy_percent']:.3f}% | {row['mc_full_generated_tokens']:.2f} | {row['accuracy_difference_vs_fixed512_pp']:+.3f}pp | {row['token_saving_vs_fixed512_percent']:+.2f}% |\n"
    text += f'''
price0是accuracy-only对照，其余8档为候选。对Fixed512的单点对比只是完整表格；低token伴随低准确率不算同质量改进。前沿线段表示开发MC均值的策略混合，不是新执行的混合服务。

## 三个目标实验的状态

1. 同准确率：本轮只提供开发题上的token前沿估计，完整目标表见CSV；新控制器的真实GPU费用/响应时间尚未测量。
2. 同资源：开发token上限差为{gap_text}；不能把该数值当作新官方test准确率提升。
3. 联合关系：图展示8档候选、312个对照点与两条效率前沿；没有新实测cost/latency曲面，因此不绘制伪等成本线或声称跨模型比例定律。

原A64/B64三个实测实验仍按[独立复核结果](ADVANTAGE_REPLICATION_RESULTS.md)报告，B64没有复现A64的优势。此次训练没有修改两组测试或复用它们选新price。

![训练开发前沿与收益排序](../artifacts/stop-gain-lora-20261112/development-tradeoff.png)

## 复核与预算

全部五份adapter/头共6,084,250个参数值已检查，27,648个预测标量从序列化权重和保存特征独立重算；该复核不在本机重跑完整Qwen编码器。2,304次动作选择、9个MC操作点、全部312点对照及门槛已重算。最终拟合896题的预测只用于序列化核验及明确标记的拟合诊断，不进入OOF结果。

GPU已停止。本轮完整分配{closed['rounded_allocated_seconds']}秒，保守增量${closed['closed_incremental_conservative_planning_usd']:.5f}，累计${closed['closed_cumulative_conservative_planning_usd']:.5f}；距已授权70美元上限约${closed['remaining_to_authorized_cap_usd']:.5f}。这是包含存储/网络预留的保守规划，不是发票或优惠券余额。{cleanup}

下一轮应先改善收益标签并做on-policy混合批次校准，再冻结模型到未使用问题确认。最小计划为128道新开发题、每动作4次配对重复，保留必要强对照并进行新64题确认；预计需要1张24GB L4约5–6小时、额外预算约7–8美元，须另行授权后才能启动。更多检查点、MATH-500及跨backbone的论文确认不在此估算内。

[登记协议](STOP_GAIN_LORA_PROTOCOL.md) · [全部开发结果](../artifacts/stop-gain-lora-20261112/DEVELOPMENT_REPORT.json) · [权重/头复核](../artifacts/stop-gain-lora-20261112/TRAINING_AUDIT.json) · [策略/门槛复核](../artifacts/stop-gain-lora-20261112/DEVELOPMENT_VALIDATION.json) · [全部操作点CSV](../artifacts/stop-gain-lora-20261112/operating-points.csv) · [同质量CSV](../artifacts/stop-gain-lora-20261112/equal-accuracy-tokens.csv) · [费用闭账](../artifacts/stop-gain-lora-20261112/FINAL_ALLOCATION.json)。
'''
    Path('docs/STOP_GAIN_LORA_RESULTS.md').write_text(text)


if __name__ == '__main__': write_results()
