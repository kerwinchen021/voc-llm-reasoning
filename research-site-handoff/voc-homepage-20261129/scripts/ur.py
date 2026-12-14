import json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
s=open('/mnt/user-data/uploads/LLM Generative AI/research-site-handoff/voc/assets/replays/leaderboard/index.html').read()
i=s.find('const M=')+8; M,_=json.JSONDecoder().raw_decode(s[i:])
EN={'s1 预算强制（调到省一半）':('s1 budget forcing',(-3,-0.2),'right'),'DEER（论文默认）':('DEER',(0,-1.3),'center'),'DEER（调参（省不到一半））':('DEER (tuned)',(0,0.8),'center'),
 'CoDE-Stop（论文默认）':('CoDE-Stop',(2,-0.9),'left'),'CoDE-Stop（调参（省不到一半））':('CoDE-Stop (tuned)',(2,0.4),'left'),
 'Dynasor-CoT（论文默认）':('Dynasor-CoT',(2,-0.8),'left'),'Dynasor-CoT（调到省一半）':('Dynasor-CoT (tuned)',(2,0.2),'left'),
 '答案收敛早停（论文默认）':('Answer-conv. stop',(-2,-1.2),'right'),'答案收敛早停（调到省一半）':('Answer-conv. (tuned)',(2,0.9),'left'),
 'HALT 熵停止（调参（省不到一半））':('HALT',(-2,0.5),'right'),'NoThinking':('NoThinking',(2,0.4),'left'),'NoThinking ×4 投票':('NoThinking ×4 vote',(2,-0.9),'left'),
 'Original70 ×4 投票':('Original70 ×4 vote (−300% tokens)',(3,-0.4),'left'),'自洽投票（原生思考 ×4）':('Self-consistency ×4 (−556%)',(3,0.6),'left'),'ESC 早停自洽':('ESC (−432%)',(3,-1.3),'left'),
 '原生思考 1024 + 完整作答':('Native thinking 1024',(2,0.5),'left'),'原生思考 1024 + 短答':('Native 1024 + short answer',(-2,1.6),'right')}
fig,ax=plt.subplots(figsize=(9,5.2),dpi=200)
ax.add_patch(plt.Rectangle((50,0.1),35,15,color='#2e7d4f',alpha=0.09,lw=0))
ax.axhline(0,color='#999',lw=0.8,ls='--'); ax.axvline(50,color='#999',lw=0.8,ls='--')
for r in M:
    x=max(float(r['saving_pct']),-100); y=float(r['delta_pp'])
    if r['origin']=='ours':
        ax.scatter(x,y,s=90 if '512' in r['name'] else 45,c='#1f5f8b',edgecolor='k' if r['gpu']=='RTX 4090' else 'none',zorder=5); continue
    if r['origin']=='baseline': continue
    nm,(dx,dy),ha=EN[r['name']]; col='#c0392b' if r['origin']=='external' else '#9aa6a2'
    ax.scatter(x,y,s=45,c=col,alpha=0.85,zorder=4); ax.annotate(nm,(x,y),(x+dx,y+dy),fontsize=7,color='#8e2a1f' if r['origin']=='external' else '#555',ha=ha)
ax.scatter(0,0,s=60,c='#555',marker='s',zorder=6); ax.annotate('Original70 (baseline)',(0,0),(2,-1.4),fontsize=7.5,color='#333')
ax.annotate('VoC v60 (ours)\n+2.7 to +4.1 pp accuracy\n54–56% fewer tokens\n8/8 cells (5090), 11/12 (4090)',(54,4.3),(14,10),fontsize=8.5,color='#1f5f8b',fontweight='bold',arrowprops=dict(arrowstyle='->',color='#1f5f8b'))
ax.text(84,14.3,'target region:\n≥ +0.1 pp in every cell\n≥ 50% fewer tokens',fontsize=7,color='#2e7d4f',ha='right',va='top')
ax.set_xlim(-105,85); ax.set_ylim(-17,15)
ax.set_xlabel('generated tokens saved vs Original70 (%)  →'); ax.set_ylabel('accuracy change vs Original70 (points)')
ax.set_title('Qwen3-0.6B · 1,100 dev questions (MMLU-Pro math + TabMWP) · 4–6 seeds · each method vs Original70 on the same GPU',fontsize=8.5,color='#444')
for sp in ('top','right'): ax.spines[sp].set_visible(False)
plt.tight_layout(); plt.savefig('/mnt/user-data/outputs/method/fig_upper_right.png'); print('ok')
