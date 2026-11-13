"""Plot the four measured operating points and paired speed effects."""
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

from scripts.plot_comparison import save_figure
from scripts.quality_speed_design import STUDY


def draw():
    data=json.loads((STUDY/'RESULTS.json').read_text())
    m={r['name']:r for r in data['measurements']}
    c=data['comparisons']
    fixed,guard='#355d7d','#a72d41'
    ink,quiet='#1e2c38','#546873'
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
                         'font.size':9,'text.color':ink,'axes.labelcolor':ink,'xtick.color':quiet,'ytick.color':quiet,
                         'axes.edgecolor':'#9aabb3','svg.fonttype':'none'})
    fig,ax=plt.subplots(1,2,figsize=(12.6,5.2),gridspec_kw={'width_ratios':[1.03,1]})
    fig.subplots_adjust(left=.088,right=.975,bottom=.245,top=.75,wspace=.47)
    fig.text(.086,.947,'Accuracy and inference speed on the same 128 questions',size=17,weight='bold')
    fig.text(.087,.886,'GSM8K fresh holdout    /    Qwen3-0.6B FP16    /    NVIDIA L4    /    batch 8',size=10,color=quiet)
    a,b=ax
    a.set_title('A   When does the last answer in a batch return?',loc='left',weight='semibold',size=10.5,pad=13)
    with (STUDY/'batches.csv').open() as f: blocks=list(csv.DictReader(f))
    positions=np.arange(4)
    names=['eager/Fixed384','eager/QualityVoC','graph/Fixed384','graph/QualityVoC']
    for x,name in enumerate(names):
        values=np.array([float(row['wall_s']) for row in blocks if row['name']==name])
        col=fixed if name.endswith('/Fixed384') else guard
        # Display exactly one dot per physical batch; the deterministic offsets have no statistical meaning.
        jitter=np.linspace(-.145,.145,len(values))[np.argsort(np.argsort(values))]
        a.scatter(x+jitter,values,s=16,color=col,alpha=.42,lw=0,zorder=3)
        a.plot([x-.21,x+.21],[m[name]['mean_batch_s']]*2,color=col,lw=2.8,zorder=4)
    a.set_xticks(positions,['Fixed384','VoC','Fixed384','VoC'])
    a.set_xlim(-.46,3.46);a.set_ylabel('End-to-end batch time (seconds)');a.axvline(1.5,color='#c6d2d8',lw=.9)
    a.grid(axis='y',color='#e0e8eb',lw=.7);a.set_axisbelow(True)
    for x,text in ((.25,'Eager'),(.75,'CUDA Graph')):
        a.text(x,-.178,text,ha='center',transform=a.transAxes,weight='semibold',color=quiet)
    b.set_title('B   How much accuracy and speed changed',loc='left',weight='semibold',size=10.5,pad=13)
    refs=['graph/QualityVoC vs eager/Fixed384','graph/Fixed384 vs eager/Fixed384','graph/QualityVoC vs graph/Fixed384']
    labels=['VoC + graph vs eager fixed','Fixed on graph vs eager','VoC vs fixed on graph']
    for i,key in enumerate(refs):
        val=c[key]['batch_time_saved_percent'];lo,hi=val['paired_block_95'];color=guard if i!=1 else fixed
        b.plot([lo,hi],[i,i],color=color,alpha=.65,lw=2)
        b.scatter(val['value'],i,s=40,c=color,zorder=3)
        wins,losses=c[key]['wins'],c[key]['losses']
        b.text(.99,i+.18,f'{wins} gained · {losses} lost',transform=b.get_yaxis_transform(),ha='right',size=8,color=quiet)
    b.axvline(0,ls='--',lw=1,c='#728794');b.set_yticks(range(3),labels,size=8.2)
    b.set_ylim(2.55,-.5);b.xaxis.set_major_locator(MaxNLocator(5));b.grid(axis='x',color='#e0e8eb',lw=.7);b.set_axisbelow(True)
    b.set_xlabel('Mean batch time saved (%)')
    fig.text(.087,.072,'Each dot is a measured batch. Horizontal bars in A mark the mean. Intervals in B resample the 16 matched blocks together.',size=8,color=quiet)
    fig.text(.087,.032,'Gained and lost count individual questions against the stated reference. Model loading and disjoint warm-up are reported separately.',size=8,color=quiet)
    save_figure(fig,STUDY/'01-accuracy-and-speed');plt.close(fig)

    fig,ax=plt.subplots(1,2,figsize=(12.0,4.9))
    fig.subplots_adjust(left=.085,right=.97,top=.75,bottom=.21,wspace=.34)
    fig.text(.083,.94,'Operating points at fixed and guarded reasoning budgets',size=17,weight='bold')
    fig.text(.084,.875,'Four physical measurements on identical questions    /    default continuation allowance 384 tokens',size=10,color=quiet)
    # Faceting keeps points readable when the two runtimes coincide in tokens and accuracy.
    for axis,mode,title in zip(ax,('eager','graph'),('A   Eager execution','B   CUDA Graph decoding')):
        axis.set_title(title,loc='left',weight='semibold',size=11,pad=12)
        for p,col,mark,off in [('Fixed384',fixed,'s',(0,13)),('QualityVoC',guard,'o',(0,-18))]:
            r=m[mode+'/'+p];x,y=r['tokens'],r['accuracy']
            axis.scatter(x,y,s=65,c=col,marker=mark,linewidth=1,edgecolor='white',zorder=4)
            axis.annotate(f"{p}  ·  {r['correct']}/128",xy=(x,y),xytext=off,textcoords='offset points',ha='center',
                          color=col,fontsize=8.5,weight='semibold')
        xx=[r['tokens'] for r in m.values()];yy=[r['accuracy'] for r in m.values()]
        dx=max(12.,np.ptp(xx));dy=max(.025,np.ptp(yy))
        axis.set(xlim=(min(xx)-.65*dx,max(xx)+.65*dx),ylim=(min(yy)-.55*dy,max(yy)+.55*dy),
                 xlabel='Mean full generated tokens per question',ylabel='Accuracy')
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=1));axis.xaxis.set_major_locator(MaxNLocator(5))
        axis.grid(color='#e0e8eb',lw=.7);axis.set_axisbelow(True)
    fig.text(.084,.06,'Markers show observed means. The guarded policy only shortens the continuation to 256 when predicted loss risk is below its frozen cutoff.',
             size=8,color=quiet)
    save_figure(fig,STUDY/'02-token-accuracy');plt.close(fig)


if __name__=='__main__':
    draw()
