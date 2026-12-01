"""Extra rows for the single VoC leaderboard (2026-12-01): (1) our other tracks (v63-v67, per-token v66/v66c) with Original70 on the
same questions (RTX 5090, mean of 4 seeds per question; only Qwen3-0.6B has an Original70), (2) related papers that are not
reproduced in our setting, with their idea. Output: extra_rows.json (consumed by leaderboard/build_station_page.py)."""
import json, sys
import numpy as np

src = open('/root/w/lb/build_lb.py').read(); cut = src.index('def headline(rows):')
g = {'__name__': 'x'}; sys.argv = ['x', '/tmp/lbout']; exec(compile(src[:cut], 'b', 'exec'), g); tracks = g['tracks']
L = json.load(open('/root/w/lb/lb_perq.json'))['base_o70_5090']['res']
perq = {}
for k, (ok, c) in L.items():
    p, q, s = k.split('|'); perq.setdefault(q, []).append((ok, c))


def qset(p): return sorted({json.loads(l)['id'] for l in open(p)})


SETS = {'t06bv67': qset('/root/w/v67/res/06b/w/writeups.jsonl'), 'tok6b': qset('/root/w/v66/res/traces.jsonl'),
        'tok6b_more': qset('/root/w/v66c/r06/traces.jsonl')}
SETTING = {'t17b': 'v63/v64：1,100 题，每题最多 8 个样本', 't06b': 'v63/v64：1,100 题，每题最多 8 个样本',
           't17bv65': 'v65：1,100 题 × 6 条采样轨迹', 't06bv65': 'v65：1,100 题 × 6 条采样轨迹',
           't17bv67': 'v67：200 题 × 2 条轨迹', 't06bv67': 'v67：300 题 × 2 条轨迹',
           'tok6b': 'v66：200 题 × 2 条轨迹，每 token 决策', 'tok6b_more': 'v66c：另 300 题 × 2 条轨迹，每 token 决策',
           'tok7b': 'v66c：200 题 × 2 条轨迹，每 token 决策'}


def o70(qs):
    qs = qs if qs is not None else list(perq)
    return 100 * np.mean([np.mean([x[0] for x in perq[q]]) for q in qs]), float(np.mean([np.mean([x[1] for x in perq[q]]) for q in qs]))


rows = []
for t in tracks:
    model = 'Qwen3-1.7B' if '1.7B' in t['title'] else 'Qwen3-0.6B'
    ref = o70(SETS.get(t['id'])) if model == 'Qwen3-0.6B' else (None, None)
    for r in t['rows']:
        m = r['method']; ours = r['ours']
        ext = any(s in m for s in ('Dynasor', 'DEER', 'LYNX', 'DeepConf'))
        origin = 'ours' if ours else ('external' if ext else 'control')
        d = dict(name=m, origin=origin, setting=SETTING[t['id']], model=model, acc=round(r['acc'], 2), tok=round(r['tok'], 1), date=r['date'],
                 note=r.get('note', ''), track=t['title'])
        if ref[0] is not None:
            d.update(o70_acc=round(ref[0], 2), o70_tok=round(ref[1], 1), delta=round(r['acc'] - ref[0], 2), saving=round(100 * (1 - r['tok'] / ref[1]), 1))
        rows.append(d)

# related papers NOT reproduced in our setting (reproduced ones are rows of the standard table and carry their own description)
P = [
 dict(name='Knowing When to Quit（动态中途放弃）', cite='Davidov et al., ICML 2026, arXiv:2604.18419', url='https://arxiv.org/abs/2604.18419', tag='★ 基线：每个 token 判断是否中止',
      cat='每 token 中止 / 放弃', trained='只训练一个小探针（两层 MLP，约 1 万参数），不改大模型',
      idea='每生成一个 token，用最后一层隐状态估计“这条推理最终答对的概率”；低于放弃收益就立刻停下，把题交给人或更强的模型。动作只有三种：继续写、放弃、正常写完。阈值也可以按目标放弃比例设。',
      diff='它的“停”是放弃作答、转交别人，目的是少浪费在注定答错的推理上；我们的“停”是现在就给出答案，目标是准确率 − λ×token。它的策略是单一阈值（取最高），没有学“何时按概率抽”。',
      status='未复现：我们的设置要求每题都给答案，没有“转交”这个出口。'),
 dict(name='CoT2-Meta（预算内的元认知控制）', cite='Ma et al., 2026, arXiv:2603.28135', url='https://arxiv.org/abs/2603.28135', tag='★ 基线：元控制器的几种固定动作',
      cat='元控制 / 树搜索', trained='不训练（training-free）',
      idea='把推理分成两层：底层照常写思维链，上层“元控制器”看部分推理的打分（在线过程评估器给分），决定扩展、剪枝、修复、停止还是放弃；所有生成、打分、修复都计入同一个预算。',
      diff='决策依据是外部打分器给每一步的分数和固定阈值，没有学到的价值函数；我们用模型自己的隐状态训练小网络，每个 token 都决策，并学“取最高还是抽样”。',
      status='未复现：需要一个可靠的过程打分器和树搜索，0.6B 模型做打分器不可靠。'),
 dict(name='Meta-Reasoner', cite='Sui et al., 2025, arXiv:2502.19918', url='https://arxiv.org/abs/2502.19918', tag='元控制',
      cat='元控制', trained='不训练大模型；用上下文多臂老虎机在线选策略',
      idea='模型定期写一段进度小结，元模块用上下文老虎机从几种高层策略里选一个（继续并给建议、回溯到出错处、换思路从头来），再让模型接着推理。',
      diff='决策粒度是“每段推理一次”，动作是改提示；我们是每个 token 一次，动作是停/续写/重采。', status='未复现。'),
 dict(name='MERA（推理与控制解耦）', cite='Ha et al., ACL 2026', url='https://aclanthology.org/2026.acl-long.304.pdf', tag='元控制',
      cat='元控制（需微调）', trained='监督微调 + 强化学习，改模型权重',
      idea='把思考拆成“推理段”和“控制段”，控制段显式决定继续、回溯还是结束，先用构造的数据做监督微调，再单独优化控制策略。',
      diff='要微调大模型；我们不改模型，只在旁边训练小网络。', status='未复现（需要微调）。'),
 dict(name='OS-Pruner（最优停止剪枝）', cite='Ehab et al., NeurIPS 2026, arXiv:2607.11089', url='https://arxiv.org/abs/2607.11089', tag='相近：同样是“准确率 − λ×长度”',
      cat='学到的停止策略', trained='训练轻量停止策略，不改大模型',
      idea='把剪枝思维链写成最优停止问题：给定推理前缀，学“继续想是否值它的 token 成本”，目标显式是最终准确率减去长度代价，用户可调代价系数。',
      diff='目标函数和我们一样；它只决定何时停止思考。我们还在写答案时每 token 退出、同一轨迹续写和重采，并学随机策略。', status='未复现。'),
 dict(name='Same Beliefs, Different Policies', cite='2026, arXiv:2610.30450', url='https://arxiv.org/abs/2610.30450', tag='相近：价格不同、信念相同',
      cat='学到的停止策略', trained='训练可复用的“信念”探针，再为不同 token 价格拟合策略',
      idea='先训练几种信念：现在停会不会对、写完会不会对、以后会不会变对、现在的答案是否和写完时相同；再对每个 token 价格单独拟合一个停止策略，信念部分不用重训。',
      diff='和我们的“退出头 + 继续头”很像；我们另外学了随机性（何时取最高、何时抽）和答案内退出。', status='未复现。'),
 dict(name='TERMINATOR', cite='Nagle et al., ICML / NeurIPS 2026, arXiv:2603.12529', url='https://arxiv.org/abs/2603.12529', tag='学到的退出点',
      cat='学到的停止探针', trained='训练逐 token 探针，不改大模型',
      idea='事后找出每条思维链里最终答案第一次出现的位置作为标签，训练逐 token 探针预测“答案是否已经出现”，最近 10 个预测多数为是就插入 </think> 退出。',
      diff='标签是“答案首次出现”，只停止思考；我们直接优化准确率 − λ×token。', status='未复现。'),
 dict(name='When Does Learning to Stop Help?（LearnStop）', cite='Dong et al., 2026, arXiv:2606.30852', url='https://arxiv.org/abs/2606.30852', tag='相近：同样含 MMLU-Pro 与 Qwen3',
      cat='学到的停止策略', trained='逻辑回归停止器（只用前缀可观测特征，不用隐状态）',
      idea='在 18 个任务 × 模型组合上比较学到的停止器和单一置信度阈值，发现答案来回变化、正确性证据分散时学习才有用，否则一个阈值就够。',
      diff='提醒我们：学到的策略不一定赢阈值。我们的 v68 结果里，学到的退出确实比固定截断高约 3.5 个百分点。', status='未复现。'),
 dict(name='EAT（</think> 之后的熵）', cite='Wang et al., 2025, arXiv:2509.26522', url='https://arxiv.org/abs/2509.26522', tag='',
      cat='无训练早停', trained='不训练',
      idea='在推理中途临时追加 </think>，看下一个 token 的熵；用指数滑动平均的方差判断是否已经稳定，稳定就退出。也能用小模型代算熵。',
      diff='单一信号 + 规则；我们用多维隐状态训练小网络。', status='未复现。'),
 dict(name='ThinkBrake', cite='2025, arXiv:2510.00546', url='https://arxiv.org/abs/2510.00546', tag='',
      cat='无训练早停', trained='不训练',
      idea='在句子边界比较“下一个最可能的 token”和 </think> 的对数概率差，差距缩小就停止思考；作者还指出事后最优停止点能大幅提高准确率。',
      diff='规则式，只停思考。', status='未复现。'),
 dict(name='Conformal Thinking', cite='Wang et al., 2026, arXiv:2602.03814', url='https://arxiv.org/abs/2602.03814', tag='',
      cat='风险控制早停', trained='不训练大模型；用校准集定阈值',
      idea='在置信度轨迹上设上、下两个阈值：够自信就停，长期不自信也停（避免在做不出的题上浪费），阈值用保形方法控制出错率。',
      diff='阈值规则 + 统计保证；我们是学到的价值函数。', status='未复现。'),
 dict(name='REFRAIN', cite='Sun et al., ACL 2026, arXiv:2510.10103', url='https://arxiv.org/abs/2510.10103', tag='',
      cat='无训练早停', trained='不训练；在线老虎机调阈值',
      idea='用两阶段判别器识别“反思但多余”的推理，再用滑动窗口 UCB 老虎机按题目难度在线调整停止阈值。', diff='规则 + 在线调参。', status='未复现。'),
 dict(name='ESTAR', cite='Wang et al., 2026, arXiv:2602.10004', url='https://arxiv.org/abs/2602.10004', tag='',
      cat='早停（需微调）', trained='LightGBM 分类器 + 监督微调 + 强化学习',
      idea='先用轨迹分类器判断何时可以安全停止，再微调模型让它自己输出 <stop>，最后用计入算力的强化学习在 <stop> 处截断。', diff='要微调大模型。', status='未复现（需要微调）。'),
 dict(name='Settle', cite='2026, arXiv:2609.38997', url='https://arxiv.org/abs/2609.38997', tag='',
      cat='早停（需微调）', trained='训练模型的“结束思考”token 分布',
      idea='沿用“未来答案是否一致”的标签，直接训练模型输出 </think> 的概率，让语言模型自己成为停止策略。', diff='要改模型权重。', status='未复现（需要微调）。'),
 dict(name='Prune to Probe', cite='Qi & Jiang, 2026, arXiv:2611.11034', url='https://arxiv.org/abs/2611.11034', tag='',
      cat='因果探针早停', trained='不做梯度训练；用因果消融选坐标、验证集定阈值',
      idea='模型给出答案后，临时关掉一组促使“继续写”的后层 MLP 坐标，看停止倾向是否明显强于随机干预；明显才提前退出，否则从原缓存继续。',
      diff='作者报告在 MMLU-Pro / Qwen3-1.7B 上只省约 1% 的计算；信号衡量的是“决策是否稳定”，不是答案对不对。', status='未复现。'),
 dict(name='SelfBudgeter', cite='Li et al., 2025, arXiv:2505.11274', url='https://arxiv.org/abs/2505.11274', tag='',
      cat='预算预测（需微调）', trained='冷启动微调 + 强化学习',
      idea='先让模型预测这道题需要多少 token，再按这个预算推理；用户也可以手动填预算。', diff='一次性预算，不在推理中途决策。', status='未复现（需要微调）。'),
]

PUB = {'Knowing When to Quit': '2026-04（ICML 2026）', 'CoT2-Meta': '2026-03', 'Meta-Reasoner': '2025-02', 'MERA': '2025-08（ACL 2026）', 'OS-Pruner': '2026-07（NeurIPS 2026）',
       'Same Beliefs': '2026-10', 'TERMINATOR': '2026-03', 'When Does Learning': '2026-06', 'EAT': '2025-09', 'ThinkBrake': '2025-10', 'Conformal Thinking': '2026-02',
       'REFRAIN': '2025-10（ACL 2026）', 'ESTAR': '2026-02', 'Settle': '2026-09', 'Prune to Probe': '2026-11', 'SelfBudgeter': '2025-05'}
for x in P:
    x['pub'] = next(v for k, v in PUB.items() if x['name'].startswith(k))
json.dump(dict(rows=rows, papers=P), open('/root/w/lb/extra_rows.json', 'w'), ensure_ascii=False, indent=0)
print(len(rows), len(P))
