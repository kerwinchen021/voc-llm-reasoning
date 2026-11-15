"""User-reviewed revision: compact graphical evidence, no narrative banners.

All sensitivity/envelope plots remain descriptive analyses of exposed data.
The renderer does not train, choose new deployment policies, or modify a paper.
"""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle,PathPatch,FancyBboxPatch
from matplotlib.path import Path as MP
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde
from scripts.draw_evidence_atlas import ROOT,INK,MUTED,LINE,TEAL,BLUE,AMBER,CORAL,setup,save,AUDIT,RECORDS
from scripts.render_decision_landscape import load,replay_surface
from scripts.repeated_pilot_model import policy_values,policy_grid
from scripts.paired_flip_stopping import upper_hull
from scripts.audit_compare_study import digest

GRAY='#D6DFE7'; PURPLE='#857A9C'


def panel(ax,label):
    ax.text(0,1.055,label,transform=ax.transAxes,fontweight='bold',size=8.5,va='bottom')
    ax.grid(color=LINE,alpha=.4,lw=.45);ax.set_axisbelow(True);ax.tick_params(length=2,labelsize=7)


def r2save(fig,out,name,record):save(fig,out,name,record)


def curve(ax,points,color,label,marker):
    hull=upper_hull(points); xy=np.array([p[:2] for p in hull])
    ax.plot(xy[:,0],100*xy[:,1],color=color,lw=1.6,label=label,zorder=3)
    ax.scatter([p[0] for p in points],[100*p[1] for p in points],s=19,c=color,marker=marker,alpha=.6,edgecolors='white',linewidth=.4,zorder=4)
    return hull


def frontier(values,c,t,decision,out):
    allv=policy_values(c,t,decision['choices']);means={k:v.mean(0) for k,v in allv.items()}
    voc=[(means[p['name']][1],means[p['name']][0],p['name']) for p in policy_grid() if p['family']=='voc' and p.get('model')=='numeric']
    base=[(means[p['name']][1],means[p['name']][0],p['name']) for p in policy_grid() if p['family']=='fixed' or (p.get('model')=='numeric' and p['family'] in ('gain','confidence'))]
    fig=plt.figure(figsize=(6.75,3.1));ax=fig.add_axes([.10,.18,.86,.73]);panel(ax,'')
    hb=curve(ax,base,BLUE,'Baseline envelope (post hoc)','s');hv=curve(ax,voc,TEAL,'VoC price grid (post hoc)','o')
    x=np.array([p[0] for p in hb]);y=np.array([100*p[1] for p in hb]);ax.fill_between(x,y,82,color=TEAL,alpha=.07,zorder=0)
    offsets={'VoC':(-37,-20),'Internal control':(-43,18),'Fixed384':(10,-6),'DEER':(7,-18)}
    for name,color in [('VoC',TEAL),('Internal control',BLUE),('Fixed384',MUTED),('DEER',AMBER)]:
        q,cost=values[name].mean(0);ax.scatter(cost,q*100,s=65,color=color,marker='D' if name=='VoC' else 'o',edgecolors='white',lw=.8,zorder=6)
        ax.annotate(name,(cost,q*100),xytext=offsets[name],textcoords='offset points',size=7,color=color,weight='bold',arrowprops=dict(arrowstyle='-',lw=.5,color=color))
    ax.set(xlim=(340,640),xticks=[350,400,450,500,550,600],ylim=(69.5,81.6),xlabel='Full generated tokens / question',ylabel='Accuracy (%)')
    ax.legend(loc='lower right',frameon=False,fontsize=7,handlelength=2.6)
    r2save(fig,out,'01-joint-target',dict(baseline_points=base,voc_points=voc,baseline_envelope=hb,voc_envelope=hv,shading='Above the observed baseline mixture envelope, within its measured cost support only; not an achieved claim.',new_selection=False))


def contour(rows,c,t,d,values,out):
    lam,tau,acc,cost,stop=replay_surface(rows,c,t,d)
    fig=plt.figure(figsize=(6.75,3.25));maps=[LinearSegmentedColormap.from_list('q',['#F5E7D5','#C0DDD4','#278C82','#125F58']),LinearSegmentedColormap.from_list('t',['#EEF2F8','#AEC5DB','#6287AA','#2D476D'])]
    for j,(z,label,levels) in enumerate([(acc,'Accuracy (%)',[72,74,76,78,80]),(cost,'Full tokens / question',[400,450,500,550])]):
        ax=fig.add_axes([.095+j*.47,.28,.365,.63]);panel(ax,'a' if j==0 else 'b')
        m=ax.pcolormesh(lam,tau,z,shading='nearest',cmap=maps[j],rasterized=False)
        cs=ax.contour(lam,tau,z,levels=[v for v in levels if z.min()<v<z.max()],colors='white',linewidths=.8)
        ax.clabel(cs,fmt='%d',fontsize=7)
        ax.scatter(.15,0,s=40,marker='D',c=CORAL,edgecolor='white',lw=.8,zorder=6)
        ax.scatter(0,-.04,s=65,marker='*',c=AMBER,edgecolor='white',lw=.8,zorder=6,clip_on=False)
        ax.set(xlim=(0,.6),ylim=(-.15,.15),xticks=[0,.15,.3,.45,.6],yticks=[-.15,0,.15],xlabel=r'Token price $\lambda$',ylabel=r'Continuation margin $\tau$' if j==0 else '')
        ax.grid(False);cb=fig.colorbar(m,cax=fig.add_axes([.095+j*.47,.105,.365,.035]),orientation='horizontal');cb.ax.tick_params(labelsize=7,length=2);cb.set_label(label,size=7,labelpad=1)
        # Compact in-panel key; the removed red boundary is not reused.
        if j==1:ax.legend(handles=[Line2D([],[],marker='D',ls='',color=CORAL,label='Frozen VoC'),Line2D([],[],marker='*',ls='',color=AMBER,label='Frozen control')],loc='upper right',frameon=True,facecolor='white',edgecolor='none',fontsize=6.7)
    r2save(fig,out,'02-paired-contours',dict(prices=lam.tolist(),margins=tau.tolist(),accuracy=acc.tolist(),full_tokens=cost.tolist(),joint_region_outline_removed=True,policy_selection=False))


def ribbon(ax,x0,x1,y0,y1,h,color,alpha=.35):
    m=(x0+x1)/2
    verts=[(x0,y0),(m,y0),(m,y1),(x1,y1),(x1,y1+h),(m,y1+h),(m,y0+h),(x0,y0+h),(x0,y0)]
    ax.add_patch(PathPatch(MP(verts,[MP.MOVETO,MP.CURVE4,MP.CURVE4,MP.CURVE4,MP.LINETO,MP.CURVE4,MP.CURVE4,MP.CURVE4,MP.CLOSEPOLY]),fc=color,ec='none',alpha=alpha))


def paired_flow(ax,matrix,total,labels=('Gain control','VoC')):
    # Rows/columns are correctness 0,1; preserve all four paired categories.
    gap=total*.12;left=matrix.sum(1);right=matrix.sum(0);starts0=[0,left[0]+gap];starts1=[0,right[0]+gap]
    u=np.zeros(2);v=np.zeros(2)
    for i in range(2):
        for j in range(2):
            h=matrix[i,j];col=TEAL if (i,j)==(0,1) else CORAL if (i,j)==(1,0) else GRAY if i==0 else BLUE
            ribbon(ax,.17,.83,starts0[i]+u[i],starts1[j]+v[j],h,col,.8 if i!=j else .24)
            u[i]+=h;v[j]+=h
    for x,starts,ns in [(.12,starts0,left),(.83,starts1,right)]:
        for k in range(2):ax.add_patch(Rectangle((x,starts[k]),.05,ns[k],fc=BLUE if k else '#A7B5C2',ec='none'))
    for x,starts,ns,ha in [(.09,starts0,left,'right'),(.91,starts1,right,'left')]:
        for k in range(2):ax.text(x,starts[k]+ns[k]/2,f'{"Correct" if k else "Wrong"}\n{ns[k]}',ha=ha,va='center',fontsize=7)
    ax.text(.12,total+gap+total*.04,labels[0],ha='center',fontsize=7.2,weight='bold');ax.text(.88,total+gap+total*.04,labels[1],ha='center',fontsize=7.2,weight='bold')
    ax.text(.40,total*.62,f'{matrix[0,1]} recovered',color=TEAL,fontsize=7.8,weight='bold',ha='center',bbox=dict(fc='white',ec='none',pad=1))
    ax.text(.60,total*.50,f'{matrix[1,0]} regressed',color=CORAL,fontsize=7.8,weight='bold',ha='center',bbox=dict(fc='white',ec='none',pad=1))
    ax.set(xlim=(-.16,1.16),ylim=(-total*.03,total*1.23));ax.axis('off')


def mechanism(values,detail,rows,c,t,out):
    fig=plt.figure(figsize=(6.75,3.1));a=fig.add_axes([.10,.33,.37,.55]);b=fig.add_axes([.55,.20,.42,.69]);panel(a,'a');panel(b,'b')
    comp=[]
    for name in ['Internal control','VoC']:
        actions=detail['choices'][name];parts=[]
        for row,ac in zip(rows,actions):parts.extend([[len(row['prefix_ids']),len(rep[ac]['reason_ids']),len(rep[ac]['final_ids'])] for rep in row['rollouts']])
        comp.append(np.mean(parts,axis=0))
    comp=np.array(comp);assert np.allclose(comp.sum(1),[values[n][:,1].mean() for n in ['Internal control','VoC']])
    for k,(label,col) in enumerate([('Shared prefix',BLUE),('Extra reasoning',AMBER),('Final answer',PURPLE)]):
        a.bar([0,1],comp[:,k],bottom=comp[:,:k].sum(1),color=col,width=.48,label=label,alpha=.85)
    for x,v in enumerate(comp.sum(1)):a.text(x,v+15,f'{v:.1f}',ha='center',size=8,weight='bold')
    a.set(xticks=[0,1],xticklabels=['Gain control','VoC'],ylabel='Mean full tokens / question',ylim=(0,700),yticks=[0,200,400,600]);a.grid(axis='x',visible=False)
    a.legend(loc='upper center',bbox_to_anchor=(.5,-.22),frameon=False,fontsize=6.5,ncol=1)
    n=detail['outcomes'];matrix=np.array([[n['Both wrong'],n['Recovered']],[n['Regressed'],n['Both correct']]])
    paired_flow(b,matrix,192)
    r2save(fig,out,'03-decision-consequences',dict(mean_cost_components=comp.tolist(),paired_correctness_matrix=matrix.tolist(),paired_repeats=192))


def predict_diagnostic(c,d,detail,out):
    p=np.array(d['predictions']['numeric']['gain'])[:,2];order=np.argsort(p,kind='stable');groups=np.array_split(order,4)
    before=c[:,:,0];after=c[:,:,2];rescue=(before==0)&(after==1);spoil=(before==1)&(after==0)
    gain=(after-before).mean(1);rank=np.argsort(-p,kind='stable');x=np.arange(97);captured=np.r_[0,np.cumsum(gain[rank])];random=x*gain.mean();ideal=np.r_[0,np.cumsum(np.sort(gain)[::-1])]
    fig=plt.figure(figsize=(6.75,2.65));a=fig.add_axes([.10,.22,.35,.67]);b=fig.add_axes([.60,.22,.36,.67]);panel(a,'a');panel(b,'b')
    rr=np.array([rescue[g].mean()*100 for g in groups]);ss=np.array([spoil[g].mean()*100 for g in groups]);pred=np.array([p[g].mean()*100 for g in groups])
    a.bar(np.arange(4),rr,color=TEAL,width=.55,alpha=.8,label='Recovered');a.bar(np.arange(4),-ss,color=CORAL,width=.55,alpha=.8,label='Regressed')
    a.scatter(np.arange(4),rr-ss,s=23,marker='D',color=INK,edgecolors='white',lw=.5,zorder=4,label='Net gain')
    a.axhline(0,c=INK,lw=.7);a.set(xticks=range(4),xticklabels=['Low','Q2','Q3','High'],ylim=(-10,23),yticks=[-10,-5,0,5,10,15,20],xlabel='Predicted-gain quartile',ylabel='Paired answer changes (%)');a.legend(frameon=False,fontsize=6.7,loc='upper left',bbox_to_anchor=(-.02,1.02));a.grid(axis='x',visible=False)
    b.plot(x,ideal,color=AMBER,lw=1.2,ls='--',label='Hindsight');b.plot(x,random,color=MUTED,lw=1,ls=':',label='Random');b.plot(x,captured,color=TEAL,lw=1.6,label='Predicted ranking')
    b.fill_between(x,captured,random,where=captured>=random,color=TEAL,alpha=.12);b.fill_between(x,captured,random,where=captured<random,color=CORAL,alpha=.15)
    b.set(xlim=(0,96),xticks=[0,24,48,72,96],xlabel='Questions assigned cap 384',ylabel='Net additional correct answers');b.legend(frameon=False,fontsize=6.6,loc='lower right');b.axhline(0,c=INK,lw=.7)
    r2save(fig,out,'04-controller-diagnostics',dict(rescue_rate_pct=rr.tolist(),spoil_rate_pct=ss.tolist(),predicted_net_pct=pred.tolist(),quartile_ids=[[detail['ids'][i] for i in g] for g in groups],captured=captured.tolist(),random=random.tolist(),hindsight=ideal.tolist(),selection=False))


def prospective(raw,out):
    v=raw['validation'];diff=np.array(v['selected']['question_accuracy'])-v['fixed384']['question_accuracy'];saving=np.array(v['fixed384']['question_tokens'])-v['selected']['question_tokens']
    assert np.array_equal(v['selected']['choices'],v['constant']['choices'])
    fig=plt.figure(figsize=(6.75,2.75));a=fig.add_axes([.065,.25,.41,.60]);b=fig.add_axes([.63,.22,.33,.65]);panel(a,'a');panel(b,'b')
    palette={-1:CORAL,-.5:'#E6A4AB',0:'#E2E8EE',.5:'#9BCFC5',1:TEAL}
    for i,d in enumerate(diff):a.add_patch(FancyBboxPatch((i%16-.41,i//16-.41),.82,.82,boxstyle='round,pad=0,rounding_size=.15',fc=palette[d],ec='none'))
    a.set(xlim=(-.7,15.7),ylim=(7.7,-.7),aspect='equal');a.axis('off')
    # A compact quantitative color key, not an explanatory paragraph.
    for i,d in enumerate([-1,-.5,0,.5,1]):a.add_patch(Rectangle((i*3.2,9),.7,.7,fc=palette[d],ec='none',clip_on=False));a.text(i*3.2+.9,9.35,f'{d*100:+g}',fontsize=6.6,va='center')
    a.text(7.5,10.9,'Correctness change (pp)',fontsize=7,ha='center')
    b.axhline(0,c=INK,lw=.7);b.axvline(0,c=INK,lw=.6)
    rng=np.random.default_rng(20261123)
    for i,d in enumerate(sorted(set(diff))):
        t=saving[diff==d];b.scatter(np.full(len(t),d*100)+rng.uniform(-2.4,2.4,len(t)),t,s=14,c=palette[d],edgecolors='none',alpha=.8)
        q=np.quantile(t,[.25,.5,.75]);b.plot([d*100,d*100],q[[0,2]],color=INK,lw=2);b.plot(d*100,q[1],'D',color=INK,ms=3.5)
    b.set(xlim=(-108,108),xticks=[-100,-50,0,50,100],xlabel='Correctness change (pp)',ylabel='Full tokens saved / question')
    r2save(fig,out,'signal-scale-screen',dict(question_accuracy_difference=diff.tolist(),question_full_tokens_saved=saving.tolist(),same_learned_constant_decisions=True))


def noise(raw,out):
    fig=plt.figure(figsize=(6.75,2.7));a=fig.add_axes([.14,.22,.34,.66]);b=fig.add_axes([.65,.22,.31,.66]);panel(a,'a');panel(b,'b')
    records={};rng=np.random.default_rng(20261123)
    for i,(key,col,label) in enumerate([('numeric',BLUE,'Numeric'),('semantic',TEAL,'Semantic'),('single_repeat',AMBER,'Single repeat')]):
        r=raw['reports'][key];delta=np.array(r['question_loss_differences']);assert len(delta)==96
        a.scatter(delta,i+rng.uniform(-.09,.09,96),s=9,color=col,alpha=.45,lw=0)
        q=np.quantile(delta,[.25,.5,.75]);a.plot(q[[0,2]],[i+.2]*2,c=col,lw=4,alpha=.4);a.plot(q[1],i+.2,'|',c=col,ms=7)
        draws=delta[rng.integers(0,96,(2000,96))].mean(1);grid=np.linspace(draws.min()-.002,draws.max()+.002,240);density=gaussian_kde(draws)(grid);density=density/density.max()*.32
        b.fill_between(grid,i,i-density,color=col,alpha=.2);b.plot(grid,i-density,color=col,lw=.8)
        lo,hi=r['paired_difference_question_bootstrap_ci95'];b.plot([lo,hi],[i+.09]*2,c=col,lw=1.3);b.plot(r['paired_mse_difference'],i+.09,'o',c=col,ms=4)
        records[key]=dict(question_difference=delta.tolist(),display_bootstrap_seed=20261123,interval=r['paired_difference_question_bootstrap_ci95'],mean=r['paired_mse_difference'])
    for ax in (a,b):ax.axvline(0,c=INK,lw=.8);ax.set(ylim=(2.45,-.5),yticks=range(3),yticklabels=['Numeric','Semantic','Single repeat'] if ax is a else []);ax.grid(axis='y',visible=False)
    a.set(xlabel='Per-question MSE − constant');b.set(xlabel='Mean paired MSE difference',xticks=[-.01,0,.01]);b.set_xlim(-.012,.013)
    r2save(fig,out,'noise-and-paired-risk',records)


def matched(raw,out):
    data=[r for r in raw['frozen'] if r['match']=='tokens' and r.get('accuracy_delta_pp') and r['target']<=800];assert len(data)==8
    fig=plt.figure(figsize=(6.75,3.1))
    for i,r in enumerate(data):
        row,col=divmod(i,4);ax=fig.add_axes([.105+col*.22,.58-row*.42,.185,.30]);panel(ax,'')
        ax.add_patch(Rectangle((0,0),4,8,fc=TEAL,alpha=.06,ec='none'));ax.axvline(0,c=INK,lw=.6);ax.axhline(0,c=INK,lw=.6)
        x=r['accuracy_delta_pp'];y=r['tokens_saved_pct'];color=TEAL if r['target']==600 else BLUE
        ax.plot(x['paired_95'],[y['value']]*2,c=color,lw=.8);ax.plot([x['value']]*2,y['paired_95'],c=color,lw=.8);ax.scatter(x['value'],y['value'],c=color,s=24,zorder=4,edgecolors='white',lw=.5)
        ax.text(.05,.94,str(r['target']),transform=ax.transAxes,ha='left',va='top',size=8,weight='bold')
        ax.set(xlim=(-3.5,3.5),ylim=(-5.5,7),xticks=[-3,0,3],yticks=[-5,0,5]);ax.tick_params(labelsize=6.8,labelleft=col==0,labelbottom=row==1)
        if col==0:ax.set_ylabel('Tokens saved (%)',size=7)
        if row==1:ax.set_xlabel('Accuracy gain (pp)',size=7)
    r2save(fig,out,'matched',dict(frozen_recipes=data,intervals='Separate pointwise paired 95% intervals; crossbars are not joint confidence regions.'))


def history_frontier(selected,allb,out):
    fig=plt.figure(figsize=(6.75,3.05));ax=fig.add_axes([.10,.19,.86,.73]);panel(ax,'')
    allp=[(float(r['full_tokens']),float(r['accuracy']),r['policy']) for r in allb]
    base=[(float(r['full_tokens']),float(r['accuracy']),r['policy']) for r in selected if r['baseline']=='True']
    voc=[(float(r['full_tokens']),float(r['accuracy']),r['policy']) for r in selected if r['voc']=='True']
    ax.scatter([p[0] for p in allp],[p[1]*100 for p in allp],s=8,c=GRAY,alpha=.7,lw=0)
    hfull=upper_hull(allp);xy=np.array([p[:2] for p in hfull]);ax.plot(xy[:,0],xy[:,1]*100,c=INK,lw=1.2,ls='--',label='Full baseline envelope (post hoc)')
    hb=curve(ax,base,BLUE,'Selected-baseline envelope','s');hv=curve(ax,voc,TEAL,'Paired VoC envelope','o')
    ax.fill_between(xy[:,0],xy[:,1]*100,82,color=TEAL,alpha=.06)
    ax.set(xlim=(350,880),ylim=(69,81),xticks=[400,500,600,700,800],xlabel='Full generated tokens / question',ylabel='Accuracy (%)');ax.legend(frameon=False,fontsize=7,loc='lower right')
    r2save(fig,out,'frontiers',dict(voc=hv,selected_baseline=hb,full_baseline=hfull,descriptive=True,extrapolation=False))


def checkpoint(raw,out):
    fig=plt.figure(figsize=(6.75,2.9));a=fig.add_axes([.06,.18,.42,.72]);b=fig.add_axes([.55,.12,.42,.77]);panel(a,'a');panel(b,'b')
    a.set(xlim=(-1,33),ylim=(37,-3),aspect='equal');a.axis('off')
    allocation={}
    for n,(key,label) in enumerate([('old','Previous'),('voc','Paired VoC')]):
        stop=raw['first_step'][key]['discretionary_stop']['n'];cont=raw['first_step'][key]['continued']['n'];allocation[key]=[stop,cont]
        for i in range(512):a.add_patch(Rectangle((i%32,n*20+i//32),.74,.74,fc=AMBER if i<stop else BLUE,ec='none'))
        a.text(0,n*20-1.5,label,fontsize=7.5,weight='bold');a.text(32,n*20-1.5,f'{stop} / {cont}',fontsize=7,ha='right')
    a.legend(handles=[Line2D([],[],marker='s',ls='',c=AMBER,label='STOP'),Line2D([],[],marker='s',ls='',c=BLUE,label='CONTINUE')],frameon=False,loc='lower center',bbox_to_anchor=(.5,-.18),ncol=2,fontsize=7)
    q=raw['first_step']['voc']['continued']['fixed384_transitions'];matrix=np.array([[q['unchanged_wrong'],q['rescue']],[q['spoil'],q['unchanged_correct']]])
    paired_flow(b,matrix,485,('Immediate STOP','Continue 384'))
    r2save(fig,out,'first-checkpoint',dict(allocation=allocation,paired_transition_matrix=matrix.tolist(),dots_are_count_encoding_not_original_question_order=True))


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);setup()
    values,detail,rows,c,t,d,model=load(a.source)
    frontier(values,c,t,d,a.output);contour(rows,c,t,d,values,a.output);mechanism(values,detail,rows,c,t,a.output);predict_diagnostic(c,d,detail,a.output)
    paths=['artifacts/signal-scale-20261114/run-20261114-rtx3090/RESULTS.json','artifacts/repeated-noise-decomposition-20261114/DIAGNOSTIC.json','artifacts/paired-flip-stopping-20261113/RESULTS.json']
    raw=[json.loads((ROOT/p).read_text()) for p in paths];prospective(raw[0],a.output);noise(raw[1],a.output);matched(raw[2],a.output)
    prior=ROOT/'artifacts/paired-flip-stopping-20261113';selected=list(csv.DictReader((prior/'measurements.csv').open()));allb=list(csv.DictReader((prior/'all-baselines.csv').open()));history_frontier(selected,allb,a.output);checkpoint(raw[2],a.output)
    for name,obj in [('PLOTTED_DATA',RECORDS),('FIGURE_QA',AUDIT)]: (a.output/(name+'.json')).write_text(json.dumps(obj,indent=2)+'\n')
    (a.output/'PROVENANCE.json').write_text(json.dumps(dict(created_utc=datetime.now(timezone.utc).isoformat(),source_sha256={p:digest(ROOT/p) for p in paths},script_sha256=digest(Path(__file__)),new_experiments=False,approved=False,narrative_titles_and_footers=False),indent=2)+'\n')
    print(json.dumps(AUDIT,indent=2));assert not any(x['text_outside_canvas'] for x in AUDIT)


if __name__=='__main__':main()
