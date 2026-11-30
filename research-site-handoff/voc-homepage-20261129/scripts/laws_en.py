import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
d=json.load(open('/root/w/v63/vizdata18b.json')); H={m:json.load(open(f'/root/w/v63/HPOOL_{m}.json'))['_frontier'] for m in ('06b','17b')}
C={'06b':'#1f6f8b','17b':'#d0632a'}; N={'06b':'Qwen3-0.6B','17b':'Qwen3-1.7B'}
fig,axs=plt.subplots(1,3,figsize=(15,4.6),dpi=180)
ax=axs[0]
for r in d['law1']:
    k=np.arange(1,9); ax.loglog(k,r['cov'],'-o',ms=2.5,lw=1.2,color=C[r['m']],alpha={0.3:0.45,0.6:0.7,1.0:1}[r['T']])
ax.set_xticks([1,2,4,8]); ax.set_xticklabels([1,2,4,8]); ax.set_yticks([0.25,0.3,0.4,0.5,0.6]); ax.set_yticklabels(['.25','.30','.40','.50','.60'])
ax.minorticks_off(); ax.set_xlabel('samples k'); ax.set_ylabel('1 − pass@k (all samples wrong)')
ax.set_title('Law 1  ·  value of another sample\n1 − pass@k ≈ c·k$^{-α}$, α = 0.36–0.44 (0.6B), 0.29–0.34 (1.7B)',fontsize=10)
for m in C: ax.plot([],[],color=C[m],label=N[m])
ax.legend(fontsize=8,frameon=False)
ax=axs[1]
rows=d['law2']; tc={0.3:'#3f7fb0',0.6:'#e0893f',1.0:'#9b3d72'}
for i,r in enumerate(rows):
    for k,T in enumerate(r['best']):
        g=r['acc']['1.0' if T==1.0 else str(T)][k]-r['acc']['0.3'][k]
        ax.add_patch(plt.Rectangle((k,len(rows)-1-i),0.95,0.9,color=tc[T]))
        ax.text(k+0.47,len(rows)-1-i+0.45,f'{T}' if T!=0.3 else '0.3',ha='center',va='center',color='w',fontsize=8,fontweight='bold')
ax.set_xlim(0,8); ax.set_ylim(0,len(rows)); ax.set_xticks(np.arange(8)+0.47); ax.set_xticklabels(range(1,9)); ax.set_xlabel('samples k')
ax.set_yticks(np.arange(len(rows))+0.45); ax.set_yticklabels([r['st'].replace('06b_L','0.6B, L=').replace('17b_L','1.7B, L=') for r in rows][::-1],fontsize=8)
ax.set_title('Law 2  ·  when to be random\nvote-optimal temperature T* rises with the sample budget',fontsize=10)
for sp in ax.spines.values(): sp.set_visible(False)
ax.tick_params(length=0)
ax=axs[2]
for m in C:
    pts=sorted([p for p in d['pts'] if p[2]==m]); f=[]; b=-1
    for p in pts:
        if p[1]>b: b=p[1]; f.append(p)
    xs=[p[0] for p in f]+[7000]; ys=[p[1] for p in f]+[f[-1][1]]
    ax.step(xs,ys,where='post',color=C[m],lw=2,label=f'{N[m]} majority vote')
    sp=H[m]['points']; xs=[p[0] for p in sp]+[7000]; ys=[p[1] for p in sp]+[sp[-1][1]]
    ax.step(xs,ys,where='post',color=C[m],lw=2,ls=':',label=f'{N[m]} hidden-state selector')
    a,bb={'06b':(0.086,0.0486),'17b':(0.088,0.0539)}[m]; B=np.geomspace(300,7000,50); ax.plot(B,100*(a+bb*np.log(B)),'--',color=C[m],lw=0.8,alpha=0.7)
    B=np.geomspace(600,7000,50); ax.plot(B,100*(H[m]['a']+H[m]['b']*np.log(B)),'-.',color=C[m],lw=0.8,alpha=0.7)
ax.set_xscale('log'); ax.set_xlim(300,7000); ax.set_ylim(34,61); ax.set_xticks([500,1000,2000,4000]); ax.set_xticklabels(['500','1k','2k','4k']); ax.minorticks_off()
ax.set_xlabel('tokens per question B'); ax.set_ylabel('best accuracy (%)')
ax.set_title('Law 3  ·  compute-optimal frontier\nmajority vote +3.4–3.7 pts per doubling; selector +5.1–5.2',fontsize=10)
ax.legend(fontsize=7,frameon=False,loc='upper left')
for a in axs[[0,2]]:
    for s_ in ('top','right'): a.spines[s_].set_visible(False)
fig.text(0.5,0.005,'Development data: 1,100 questions (477 MMLU-Pro math + 623 TabMWP), 2 models × 3 thinking caps × 3 temperatures × 8 samples.',ha='center',fontsize=8,color='#666')
plt.tight_layout(rect=(0,0.03,1,1)); plt.savefig('/mnt/user-data/outputs/method/fig_laws_en.png'); print('ok')
