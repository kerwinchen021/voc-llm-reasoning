"""Report the registered frozen primary and every three-experiment comparison."""
from pathlib import Path
import argparse,json
from scripts.audit_compare_study import digest,require
from scripts.write_dense_stop_report import NAMES,number,resources


def uncertainty(record):
    ci=record['bootstrap_95']
    if ci is None:return f"未给无条件95%区间；共同可达{100*record['feasible_resample_fraction']:.2f}%"
    return f'[{ci[0]:+.2f}, {ci[1]:+.2f}]'


def render(public,output):
    public,output=Path(public),Path(output)
    a=json.loads((public/'analysis/ANALYSIS.json').read_text())
    audit=json.loads((public/'AUDIT.json').read_text())
    lock=json.loads((public/'run/model/CONFIRMATION_LOCK.json').read_text())
    registration=json.loads((public/'REGISTRATION.json').read_text())
    require(audit['status']=='passed' and a['status']=='complete' and audit['frozen_model_inputs_unchanged'],
        'Require audited independent frozen confirmation')
    contrast=a['primary_direct_contrast'];byid={p['configuration_id']:p for p in a['points']}
    p,b=[byid[contrast[k]] for k in ('candidate','baseline')]
    require(lock['primary_configuration']==contrast['candidate']==registration['primary_configuration']
        and len(a['points'])==19 and len(a['groups']['All baselines'])==15,'Changed registered comparison')
    n=a['questions'];short=lambda s:s.split('::')[-1]
    pct=lambda v:'不可达' if v is None else f'{100*v:.2f}%'
    link=lambda f:'../'+public.as_posix()+'/'+f
    correct=lambda r:round(n*r['accuracy'])
    lines=[f'# 冻结 Dense Stop 独立确认：{n} 道新题、19 个实测配置','',
        '本次只确认原探索性 joint price0.12，不训练新控制器、不重新校准，不部署前两轮未通过开发门槛的新LoRA。回答模型固定为Qwen3-0.6B，单张新加坡L4，batch=8；全部19配置共享相同的新题集。主设置、4候选/15对照与题数选择规则均在本次答案生成前登记。','',
        '原Dense64的joint0.12与Fixed512均答对48/64，少21.08% tokens、20.16%响应时间、4.62% GPU美元。该旧结果是事后选点；本次是提前锁定该点的新题确认。两个题集分别报告，不适应性合并成一个显著性检验。','',
        '## 主对比：提前锁定的 joint0.12 vs Fixed512','',
        '| 指标 | 冻结VoC主设置 | Fixed512 | 差值或节省 | 配对块 bootstrap 95% 区间 |',
        '|---|---:|---:|---:|---|',
        f"| 正确数 / 准确率 | {correct(p)}/{n} · {100*p['accuracy']:.2f}% | {correct(b)}/{n} · {100*b['accuracy']:.2f}% | {contrast['accuracy_difference_pp']:+.2f} pp | {uncertainty(contrast['accuracy_difference_pp_interval'])} pp |"]
    for metric,key in [('full_generated_tokens','token_saving_percent'),('gpu_usd_per_query','gpu_dollar_saving_percent'),('request_latency_mean_seconds','latency_saving_percent')]:
        lines.append(f"| {NAMES[metric]} | {resources(p[metric],metric)} | {resources(b[metric],metric)} | {contrast[key]:+.2f}% | {uncertainty(contrast[key+'_interval'])}% |")
    if correct(p)<correct(b):
        verdict='本次主设置答对更少；资源下降只能解释为准确率与资源的取舍，不能写成同准确率改进。'
    elif correct(p)==correct(b):
        verdict='本次主设置与Fixed512样本正确数相同；对应节省是该样本的直接观察。准确率差区间仍需单独判断，不能据此认定总体等效。'
    else:
        verdict='本次主设置的样本正确数更高；是否存在资源改善见上表及配对区间。小样本正差不能证明普遍优势。'
    lines+=['','**主结果解释：**'+verdict,'',
        '**Fixed512**先生成最多256个思考token，再追加最多512个思考token，并保留独立最多4096个最终回答token。完整tokens计入检查点、继续/停止后的生成和最终回答；不使用简短回答提示。GPU美元为实测物理批次墙钟按目录GPU单价折算，平均响应时间按每题请求计算，两者均保留控制器开销。','',
        '## 全部候选直接比较：次要设置不能替换主设置','',
        '| 角色 / price | 正确数 | 相对Fixed512准确率 | tokens节省 | GPU美元节省 | 响应时间节省 |','|---|---:|---:|---:|---:|---:|']
    contrasts=json.loads((public/'analysis/EXPLORATORY_CONTRASTS.json').read_text())['contrasts']
    for r in contrasts:
        role='预先主设置' if r['registered_primary'] else '预先次要设置'
        lines.append(f"| {role} · {short(r['candidate'])} | {r['candidate_correct']}/{n} | {r['accuracy_difference_pp']:+.2f} pp | {r['token_saving_percent']:+.2f}% | {r['gpu_dollar_saving_percent']:+.2f}% | {r['latency_saving_percent']:+.2f}% |")
    lines+=['','以下前沿比较4个候选与全部15个对照。它们是完整固定网格的探索性样本前沿，不是主设置的确认检验。线段表示不依赖测试答案的整批随机混合之期望，不代表新增测量；相同准确率的不同资源最优值也可能来自不同混合。正节省表示更省，正pp表示准确率更高。','',
        '## ① 相同样本准确率，能节省多少资源','',
        '| 目标准确率 | 资源 | VoC前沿 | 全部对照前沿 | 节省 | 95% 区间 / 可达性 |','|---|---|---:|---:|---:|---|']
    for r in a['equal_accuracy']:
        m=r['metric'];saving='不可达' if r['saving_percent'] is None else f"{r['saving_percent']:+.2f}%"
        lines.append(f"| {100*r['target_accuracy']:.0f}% | {NAMES[m]} | {resources(r['voc_resource'],m)} | {resources(r['baseline_resource'],m)} | {saving} | {uncertainty(r['saving_percent_interval'])} |")
    lines+=['',f"![同准确率资源需求]({link('figures/01-equal-accuracy.png')})",'',
        '## ② 相同tokens、GPU美元或响应时间预算，准确率高多少','',
        '| 预算来源 | 资源上限 | VoC准确率 | 对照前沿准确率 | 差值 | 95% 区间 / 可达性 |','|---|---|---:|---:|---:|---|']
    for r in a['equal_budget']:
        m=r['metric'];gap='不可达' if r['advantage_pp'] is None else f"{r['advantage_pp']:+.2f} pp"
        lines.append(f"| {short(r['cap_reference'])} | {NAMES[m]} ≤ {resources(r['resource_cap'],m)} | {pct(r['voc_accuracy'])} | {pct(r['baseline_accuracy'])} | {gap} | {uncertainty(r['advantage_pp_interval'])} |")
    lines+=['',f"![同资源准确率]({link('figures/02-equal-resources.png')})",'',
        '## ③ 联合资源约束、token–accuracy关系与实测费用等高线','',
        '| 预算来源 | 同时成立的资源上限 | VoC准确率 | 对照前沿准确率 | 差值 | 95% 区间 / 可达性 |','|---|---|---:|---:|---:|---|']
    for r in a['joint_budget']:
        caps='；'.join(NAMES[m]+' ≤ '+resources(v,m) for m,v in zip(r['metrics'],r['resource_caps']))
        gap='不可达' if r['advantage_pp'] is None else f"{r['advantage_pp']:+.2f} pp"
        lines.append(f"| {short(r['cap_reference'])} | {caps} | {pct(r['voc_accuracy'])} | {pct(r['baseline_accuracy'])} | {gap} | {uncertainty(r['advantage_pp_interval'])} |")
    lines+=['',f"![同时限制tokens和时间]({link('joint-surfaces/06-joint-token-time.png')})",'',
        f"![同时限制GPU美元和时间]({link('joint-surfaces/07-joint-gpu-time.png')})",'',
        '这两张联合资源图的蓝线表示相同可达样本准确率，右侧显示相同两个上限下VoC减对照的百分点差。路径按Fixed512的两个上限同步缩放，先最大化样本准确率、再处理资源并列；不是额外实测控制器。所有19个实测点保留，网格不增加样本，没有逐格显著性宣称；表中配对区间仍是必要依据。','',
        f"![实测费用支持域内等高线]({link('figures/03-measured-cost-support.png')})",'',
        '蓝色等高线由本次19个实测配置的GPU成本在token/准确率坐标的观测凸包内插值得到。灰色区域没有观测支持；相同坐标只在费用面构造时取最低实测费用，全部原始点保留。红线包含所有策略的样本token–accuracy前沿，允许经过baseline。既不强制U形，也不以绘图网格冒充新的测量。','',
        '固定预算组有9个真实档位，可做描述性有界曲线拟合及留配置检验。候选token组仅1点、joint组仅3点，不对它们强拟合连续曲线。一种backbone的小样本不足以给出跨模型比例定律。拟合值完全不参与收益计算。','',
        f"![受控档位描述性曲线]({link('curve-fits/04-descriptive-token-curves.png')})",'',
        '## batch=8：平均响应下降不等于GPU费用同比下降','',
        f"![物理批次时钟分解]({link('batch-clocks/05-batch-clock-breakdown.png')})",'',
        '整批完成时间与批内平均响应是不同的可测量量。控制器与编码器工作均计入；整批墙钟减平均响应的差只作描述，不归因于尚未单独测量的padding、调度或假想优化。完整19配置时钟CSV、逐题服务一致性和已选动作预测误差均保留。','',
        f"![保留全部问题的逐块长尾]({link('tail-trace/08-per-block-tail.png')})",'',
        '主设置在两个实际批次耗时101.89秒和99.60秒；各自最慢请求生成4480和4366个完整tokens且答错。Fixed512对应批次为39.46和39.75秒。全部输出、错误和费用均保留。该记录不能单独区分动作选择与底层服务随机性的贡献，也不支持将删去长尾后的假想均值当成优化效果。','',
        '主设置平均整批墙钟41.74秒、平均响应19.67秒；Fixed512为31.30秒/23.33秒。主设置的整批预测平均低估41.08%，但平均响应只低估12.90%。下一步需要单独学习完整生成量的长尾风险，并在训练侧做新的物理校准，不能只优化平均tokens。','',
        '## 审计、统计范围与baseline边界','',
        f"- 正式{audit['test']['requests']}次请求的官方评分、完整生成token、实际部署选择及物理时钟已独立重算；计时侧{audit['timing']['requests']}次请求也已复核。执行源码、已冻结模型和动作选择的Git封存链均核对。",
        f"- {a['blocks']}个共同8题块，{a['bootstrap_draws']:,}次配对块bootstrap。不可达抽样保留；不可达时不将剩余抽样的条件区间标成无条件95%区间。只进行一次正式服务重复，区间不覆盖所有解码随机性。",
        '- 全部15对照包括9固定预算、3置信度停止、平均收益、旧Advantage和accuracy-only。尚未忠实复现proposal的两篇论文，不能将本结果写为击败它们。',
        '- 主配置准确率相等不能证明总体等效；次要候选与前沿区间没有事后选择/多重比较校正。相同声明seed也可能有不同服务输出，观察到的改对/改错不能全部当作动作因果效果。',
        f"- GPU美元目录单价为{audit['price']['gpu_usd_per_hour']:.7f}美元/时。逐题费用不是Google账单；加载、训练、空闲、存储及四个分配区间另记总账。",'',
        f"[全部19点CSV]({link('analysis/measurements.csv')}) · [全部4候选对比及区间]({link('analysis/EXPLORATORY_CONTRASTS.csv')}) · [正式审计]({link('AUDIT.json')}) · [服务一致性]({link('SERVING_AGREEMENT.json')}) · [预测误差]({link('FORECAST_CHECK.json')})",'']
    output.write_text('\n'.join(lines))
    return dict(output=str(output),sha256=digest(output),primary_candidate=contrast['candidate'],questions=n)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--public',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();print(json.dumps(render(a.public,a.output)))
