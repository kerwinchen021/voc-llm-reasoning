# VoC-S vs best fixed strategy at matched token budget (dev data, nested halves)
import json, sys, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
A=sys.argv[1]; OUT=sys.argv[2]
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,2,figsize=(12,4.6),sharey=False)
C_L='#d0632a'; C_F='#5d6c73'
for ax,(mo,name) in zip(axs,(('17b','Qwen3-1.7B'),('06b','Qwen3-0.6B'))):
    g=json.load(open(f'{A}/GATED_{mo}.json'))['frontier']; n=json.load(open(f'{A}/GATED_NESTED_{mo}.json'))
    fx=sorted(g['fixed_all']); xs=[p[0] for p in fx]; ys=[p[1] for p in fx]
    # running best of fixed strategies (step)
    bx,by=[],[]; best=-1
    for x,y in zip(xs,ys):
        best=max(best,y); bx.append(x); by.append(best)
    ax.step(bx,by,where='post',color='#b9c2c6',lw=1.4,ls='--',label='fixed strategies, best chosen with hindsight (optimistic)')
    pts=[]
    for b,folds in sorted(n.items(),key=lambda t:int(t[0])):
        acc=sum(f['learned'][0] for f in folds)/len(folds); tok=sum(f['learned'][1] for f in folds)/len(folds)
        fa=sum(f['fixed'][0] for f in folds)/len(folds); esc=sum(f['learned'][2] for f in folds)/len(folds)
        ft=sum(f['fixed'][1] for f in folds)/len(folds)
        pts.append((tok,acc,fa,esc,int(b),ft))
    ax.plot([p[5] for p in pts],[p[2] for p in pts],'s',color=C_F,ms=6.5,label='best fixed strategy within each budget (chosen on other half)')
    ax.plot([p[0] for p in pts],[p[1] for p in pts],'-o',color=C_L,lw=2.4,ms=7,label='VoC-S (learned probe decides; chosen on other half)')
    for tok,acc,fa,esc,b,ft in pts:
        d=acc-fa
        ax.annotate(f'{d:+.1f}', (tok,acc), textcoords='offset points', xytext=((-4,9) if d>=0 else (6,-14)), ha=('right' if d>=0 else 'left'), fontsize=9.5, color=C_L, fontweight='bold')
    ax.set_xscale('log'); ax.set_xlim(350,4200)
    ax.set_xticks([400,600,1000,1500,2000,3000,4000]); ax.set_xticklabels(['400','600','1k','1.5k','2k','3k','4k'])
    ax.set_xlabel('generated tokens per question (log)'); ax.set_ylabel('accuracy (%)')
    ax.set_title(f'{name}: VoC-S vs best fixed strategy',loc='left',fontsize=12)
    ax.grid(axis='y',color='#e6eae8')
axs[0].legend(loc='lower right',fontsize=8.6,frameon=False)
fig.text(0.01,0.005,'Numbers = VoC-S minus the best fixed strategy within the same budget cap (600, 800, 1k, 1.5k, 2k, 3k tokens), both chosen on one half of the questions and scored on the other (pp). \n1,100 dev questions (MMLU-Pro math + TabMWP). The probe is consulted on 100% of questions and escalates 45-99% of them.',fontsize=8.5,color='#5d6c73')
fig.tight_layout(rect=(0,0.06,1,1)); fig.savefig(OUT,dpi=160); print('ok',OUT)
