"""Export the three resource comparisons from a passed real-data analysis."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from scripts.audit_compare_study import digest, require


def uncertainty(row):
    bounds = row['bootstrap_95']
    return {'effect_95_lower': None if bounds is None else bounds[0],
        'effect_95_upper': None if bounds is None else bounds[1],
        'feasible_resample_fraction': row['feasible_resample_fraction'],
        'bootstrap_draws': row['total_draws']}


def write_csv(path, rows):
    with path.open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)


def export(analysis_path, audit_path, output):
    analysis_path, audit_path, output = map(Path, (analysis_path, audit_path, output))
    data, audit = (json.loads(p.read_text()) for p in (analysis_path, audit_path))
    require(audit['status'] == 'passed' and not audit['raw_files_rewritten'] and
        data['source_audit_sha256'] == digest(audit_path) and data['status'] == 'complete' and
        not data['fitted_values_used_for_advantage_metrics'], 'Require unmodified real audited comparisons')
    count=len(data['points']);candidate_count=len(data['groups'][data.get('candidate_label','Joint VoC v2')])
    baseline_count=len(data['groups']['All baselines'])
    require(count == audit['test']['configurations'] and data['questions'] == audit['test']['questions'], 'Changed measurement set')
    output.mkdir(parents=True, exist_ok=False)
    points = {p['configuration_id']: p for p in data['points']}
    direct = data['primary_direct_contrast']; primary = points[direct['candidate']]; baseline = points[direct['baseline']]
    rows = []
    for field, effect, scale, unit, effect_unit in (
        ('accuracy', 'accuracy_difference_pp', 100., 'percent', 'percentage points'),
        ('full_generated_tokens', 'token_saving_percent', 1., 'tokens per question', 'saving percent'),
        ('gpu_usd_per_query', 'gpu_dollar_saving_percent', 1000., 'GPU USD per 1000 questions', 'saving percent'),
        ('request_latency_mean_seconds', 'latency_saving_percent', 1., 'mean seconds per question', 'saving percent')):
        rows.append({'metric': field, 'candidate_value': primary[field]*scale,
            'baseline_value': baseline[field]*scale, 'value_unit': unit,
            'effect': direct[effect], 'effect_unit': effect_unit, **uncertainty(direct[effect+'_interval'])})
    write_csv(output/'primary-contrast.csv', rows)
    secondary=[]
    for contrast in data.get('secondary_direct_contrasts',()):
        candidate=points[contrast['candidate']];reference=points[contrast['baseline']]
        for field,effect,scale in (('accuracy','accuracy_difference_pp',100.),
            ('full_generated_tokens','token_saving_percent',1.),('gpu_usd_per_query','gpu_dollar_saving_percent',1000.),
            ('request_latency_mean_seconds','latency_saving_percent',1.)):
            secondary.append({'candidate':contrast['candidate'],'baseline':contrast['baseline'],'metric':field,
                'candidate_value':candidate[field]*scale,'baseline_value':reference[field]*scale,
                'effect':contrast[effect],'effect_unit':'percentage points' if field=='accuracy' else 'saving percent',
                **uncertainty(contrast[effect+'_interval'])})
    if secondary:write_csv(output/'secondary-previous-controller.csv',secondary)
    rows = []
    for row in data['equal_accuracy']:
        money = row['metric'] == 'gpu_usd_per_query'; scale = 1000. if money else 1.
        rows.append({'target_accuracy_percent': 100*row['target_accuracy'], 'metric': row['metric'],
            'resource_unit': 'GPU USD per 1000 questions' if money else 'mean seconds per question',
            'candidate_resource': None if row['voc_resource'] is None else row['voc_resource']*scale,
            'baseline_resource': None if row['baseline_resource'] is None else row['baseline_resource']*scale,
            'saving_percent': row['saving_percent'], **uncertainty(row['saving_percent_interval'])})
    write_csv(output/'equal-accuracy.csv', rows)
    rows = []
    for row in data['equal_budget']:
        money = row['metric'] == 'gpu_usd_per_query'; scale = 1000. if money else 1.
        rows.append({'metric': row['metric'], 'cap_reference': row['cap_reference'],
            'resource_unit': 'GPU USD per 1000 questions' if money else 'mean seconds per question',
            'resource_cap': row['resource_cap']*scale,
            'candidate_accuracy_percent': None if row['voc_accuracy'] is None else 100*row['voc_accuracy'],
            'baseline_accuracy_percent': None if row['baseline_accuracy'] is None else 100*row['baseline_accuracy'],
            'advantage_pp': row['advantage_pp'], **uncertainty(row['advantage_pp_interval'])})
    write_csv(output/'equal-budget.csv', rows)
    rows = []
    for row in data['joint_budget']:
        rows.append({'cap_reference': row['cap_reference'], 'gpu_usd_per_1000_cap': row['gpu_usd_per_query_cap']*1000,
            'mean_latency_cap_seconds': row['mean_latency_cap_seconds'],
            'candidate_accuracy_percent': None if row['voc_accuracy'] is None else 100*row['voc_accuracy'],
            'baseline_accuracy_percent': None if row['baseline_accuracy'] is None else 100*row['baseline_accuracy'],
            'advantage_pp': row['advantage_pp'], **uncertainty(row['advantage_pp_interval'])})
    write_csv(output/'joint-budget.csv', rows)
    strict=data['objective_isolation'];strict_rows=[]
    for r in strict['equal_accuracy']:
        strict_rows.append({'experiment':'equal_accuracy','metric':r['metric'],'target_or_cap':r['target_accuracy'],
            'effect':r['saving_percent'],'effect_unit':'saving percent',**uncertainty(r['saving_percent_interval'])})
    for r in strict['equal_budget']:
        strict_rows.append({'experiment':'equal_budget','metric':r['metric'],'target_or_cap':r['resource_cap'],
            'effect':r['advantage_pp'],'effect_unit':'percentage points',**uncertainty(r['advantage_pp_interval'])})
    r=strict['joint_budget'];strict_rows.append({'experiment':'joint_budget','metric':'both physical caps',
        'target_or_cap':json.dumps([r['gpu_usd_per_query_cap'],r['mean_latency_cap_seconds']]),
        'effect':r['advantage_pp'],'effect_unit':'percentage points',**uncertainty(r['advantage_pp_interval'])})
    strict_count=strict['resource_aware_policy_count'];strict_baselines=strict['baseline_and_ablation_count']
    strict_file='objective-isolation-six-vs-eighteen.csv' if (strict_count,strict_baselines)==(6,18) else f'objective-isolation-{strict_count}-vs-{strict_baselines}.csv'
    write_csv(output/strict_file,strict_rows)
    def fmt(value):
        if value is None:return 'N/A'
        return f'{0. if abs(value)<.005 else value:+.2f}'
    eq = {r['metric']: r for r in data['equal_accuracy'] if r['target_accuracy'] == .75}
    budget = {r['metric']: r for r in data['equal_budget'] if r['cap_reference'] == direct['baseline']}
    joint = next(r for r in data['joint_budget'] if r['cap_reference'] == direct['baseline'])
    money, time = budget['gpu_usd_per_query'], budget['request_latency_mean_seconds']
    eq_values=[eq[k] for k in ('gpu_usd_per_query','request_latency_mean_seconds')]
    if all(r['voc_resource'] is not None and r['baseline_resource'] is not None for r in eq_values):
        equal_summary=f"75%目标：GPU费用节省 **{fmt(eq['gpu_usd_per_query']['saving_percent'])}%**，平均时间节省 **{fmt(eq['request_latency_mean_seconds']['saving_percent'])}%**。"
    else:
        ours_reachable=all(r['voc_resource'] is not None for r in eq_values)
        base_reachable=all(r['baseline_resource'] is not None for r in eq_values)
        equal_summary=f"75%目标：新版VoC前沿**{'可达' if ours_reachable else '不可达'}**，baseline前沿**{'可达' if base_reachable else '不可达'}**，无法报告匹配资源节省。"
    cohort_label=f"{data['questions']}题探索性试跑" if data.get('exploratory_pilot') else f"独立{data['questions']}题"
    summary = f"""| 实验 | {cohort_label}的实测前沿比较 |
| --- | --- |
| ① 相同准确率 | {equal_summary}完整目标与可达性见CSV。 |
| ② 相同预算 | Fixed512费用预算 **${money['resource_cap']*1000:.3f}/千题**下准确率差 **{fmt(money['advantage_pp'])}pp**；其 **{time['resource_cap']:.2f}秒**平均时间预算下差 **{fmt(time['advantage_pp'])}pp**。 |
| ③ 联合约束 | 同时限制 **${joint['gpu_usd_per_query_cap']*1000:.3f}/千题、{joint['mean_latency_cap_seconds']:.2f}秒**，准确率差 **{fmt(joint['advantage_pp'])}pp**。 |

正的节省/差值有利于VoC；负值有利于baseline。比较使用全部{baseline_count}个baseline/消融配置与{candidate_count}个新版VoC配置的样本预期混合前沿；混合内点不是新实测控制器。不可达样本保留，只有所有重采样均可达时才报告无条件95%区间。完整数值、区间和可达比例见同目录CSV；原始{count}点见图目录measurements.csv。

额外的目标隔离检验见`{strict_file}`：仅将{strict_count}个同时考虑费用/时间的策略计为联合优化方法；accuracy-only与token-only（若存在）也归入对照，共{strict_baselines}个对照/消融。这是预先登记的更严格机制对照，使用同一组配对重采样；不把只考虑准确率或token的消融胜出归功于联合资源优化。
"""
    if data.get('exploratory_pilot'):
        summary+='\n此轮只有32题、4个共同问题组、一次推理重复。重采样区间仅作探索性描述，不是论文级确认，也不证明总体准确率相等或非劣；不与之前题目的分数合并。论文方法的完整复现对比仍未完成。\n'
    (output/'three-experiment-summary.md').write_text(summary)
    proof = {'source_analysis_sha256': digest(analysis_path), 'source_audit_sha256': digest(audit_path),
        'source_sha256': digest(__file__), 'questions': data['questions'], 'configurations': count,
        'raw_observations_added': False, 'fitted_values_used_for_effects': False,
        'baseline_policy_count': baseline_count, 'candidate_policy_count': candidate_count,
        'files': {p.name: digest(p) for p in sorted(output.iterdir())}}
    (output/'TABLE_PROVENANCE.json').write_text(json.dumps(proof, indent=2)+'\n')
    return proof


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('analysis', 'audit', 'output'):
        parser.add_argument('--'+name, required=True)
    args = parser.parse_args()
    result = export(args.analysis, args.audit, args.output)
    print(json.dumps({'questions': result['questions'], 'exported_files': len(result['files'])}))
