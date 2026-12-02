import json, os
d2 = json.load(open('/root/w/v68/out_full.json'))
out = []
def cfgs(d, sel):
    ch = {str(k): v for k, v in d['choice'].items()}
    return '；'.join(f"折{f}：{ch[str(f)]['choice'][sel]}" for f in (0, 1))
rows2 = [('ours_v68_pg_o70', 'v68 答案内每 token 退出（STOP/CONTINUE）：省 token 档（直接训练的随机策略，取最高）·12-01', 'PG-greedy@Original70', '目标：比 Original70 高 ≥0.5 pp 里 token 最少（在训练半边选）'),
         ('ours_v68_qgate_o70', 'v68 答案内每 token 退出（STOP/CONTINUE）：学出来的门（取最高 / 按概率抽）·12-01', 'Q-gate@Original70', '同上；每个 token 由门决定取最高还是按概率抽'),
         ('ours_v68_pg_v60', 'v68 答案内每 token 退出（STOP/CONTINUE）：保准确率档（直接训练的随机策略，取最高）·12-01', 'PG-greedy@v60', '目标：比 v60 高 ≥0.5 pp 里 token 最少；训练半边没有达标的，按规则取训练半边最准的')]
for mid, name, sel, desc in rows2:
    out.append([mid, name, desc + '；' + cfgs(d2, sel) + '；全部 4400 行（4 种子），隐状态 2×64 维', d2['perrow']['SEL:' + sel]])
if os.path.exists('/root/w/v68/out_4full.json'):
    d4 = json.load(open('/root/w/v68/out_4full.json'))
    for mid, name, sel, desc in [('ours_v68b_4act_o70', 'v68b 每 token 四个动作（STOP/CONTINUE/VERIFY/RESTART，取最高）：省 token 档·12-01', '4act-greedy@Original70', '目标：比 Original70 高 ≥0.5 pp 里 token 最少'),
                                 ('ours_v68b_4gate_o70', 'v68b 每 token 四个动作（学出来的门：取最高 / 按概率抽）·12-01', '4act-gate@Original70', '同上；门决定每一步取最高还是按 softmax 抽'),
                                 ('ours_v68b_4act_v60', 'v68b 每 token 四个动作（取最高）：保准确率档·12-01', '4act-greedy@v60', '目标：比 v60 高 ≥0.5 pp 里 token 最少（没有达标的取最准的）')]:
        if 'SEL:' + sel in d4['perrow']:
            out.append([mid, name, desc + '；' + cfgs(d4, sel) + '；全部 4400 行，隐状态 2×32 维；VERIFY / RESTART 要比其他动作高出 d 才会被选（d 在训练半边选）', d4['perrow']['SEL:' + sel]])
json.dump(out, open('/root/w/v68/V68_PERROW.json', 'w'), ensure_ascii=False)
print([o[0] for o in out])
