"""Draw physical operating points, within-support GPU cost, and the paired batch tail."""
import argparse
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

from scripts.measured_cost_surface import interpolate, vertices
from scripts.analyze_token004 import joint_envelope
from scripts.plot_comparison import fixed_mixture_envelope, save_figure
from scripts.token004_design import NEW_PRIMARY, ORIGINAL, REFERENCE, STUDY


FIXED, OLD, NEW, INK = '#385571','#bc792b','#a92538','#192c3b'
def style(name):
    if name.startswith('Fixed_'):
        return f"Fixed{name.split('_')[1]}",FIXED,'s'
    if name==ORIGINAL:
        return 'Original 0.04',OLD,'D'
    return 'Tail '+name.split('_')[1],NEW,'o'


def label_points(ax, rows):
    """Allocate label space in display coordinates, preserving every observed point."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bound = ax.get_window_extent(renderer).padded(-2)
    occupied = []
    for r in sorted(rows,key=lambda r:(r['name']!=REFERENCE,r['name']!=NEW_PRIMARY,r['tokens'])):
        label,color,_ = style(r['name'])
        xy = (r['tokens'],r['accuracy'])
        options = [(8,9),(-8,9),(8,-12),(-8,-12),(12,23),(-12,24),(15,-25),(-15,-25),
                   (22,38),(-22,38),(22,-40),(-22,-40),(33,52),(-33,-52)]
        candidates = []
        for dx,dy in options:
            t=ax.annotate(label,xy,xytext=(dx,dy),textcoords='offset points',size=8,color=color,
                          ha='left' if dx>0 else 'right',va='center')
            box=t.get_window_extent(renderer).padded(2.8)
            collision=sum(box.overlaps(o) for o in occupied)
            for point in rows:
                if box.contains(*ax.transData.transform((point['tokens'],point['accuracy']))):
                    collision+=1
            for line in ax.lines:
                line_path=line.get_path().transformed(line.get_transform())
                if line_path.intersects_bbox(box,filled=False):
                    collision+=1
            inside=bound.contains(*box.min) and bound.contains(*box.max)
            candidates.append((collision+3*(not inside),abs(dx)+abs(dy),dx,dy,box))
            t.remove()
        _,_,dx,dy,box=min(candidates,key=lambda item:item[:2])
        occupied.append(box)
        ax.annotate(label,xy,xytext=(dx,dy),textcoords='offset points',size=8,color=color,
                    ha='left' if dx>0 else 'right',va='center',weight='semibold' if r['name'] in (NEW_PRIMARY,REFERENCE) else 'normal',
                    arrowprops=dict(arrowstyle='-',color=color,lw=.6,alpha=.65,shrinkA=2,shrinkB=5))


def frontier(ax, rows, color):
    x=np.array([r['tokens'] for r in rows])
    y=np.array([r['accuracy'] for r in rows])
    if len(set(x))<2:
        return
    grid=np.unique(np.r_[np.linspace(x.min(),x.max(),160),x])
    best=fixed_mixture_envelope(np.repeat(x[:,None],len(grid),axis=1),np.repeat(y[:,None],len(grid),axis=1),grid)
    # Once the frontier's best accuracy first becomes attainable, larger budgets add no efficient point.
    end=np.flatnonzero(best >= np.nanmax(best)-1e-11)[0]+1
    ax.plot(grid[:end],best[:end],color=color,lw=2,zorder=2)


def draw(stage,phase):
    directory=STUDY/stage/phase
    data=json.loads((directory/'RESULTS.json').read_text());rows=data['measurements']
    with (directory/'batches.csv').open() as f: batches=list(csv.DictReader(f))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.edgecolor':'#a0afb7',
                         'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'text.color':INK,
                         'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    def header(fig, title):
        fig.text(.074,.945,title,weight='bold',size=19)
        role={'dev64':'Fresh development','test512':'Locked test','repeat128':'Matched second-seed subset'}[phase]
        fig.text(.075,.893,f"{role}   /   GSM8K   ·   {data['questions']} questions   ·   batch 8   ·   Qwen3-0.6B   ·   seed {data['seed']}",color='#526775',size=10)
    fig,axes=plt.subplots(1,2,figsize=(12.4,5.65))
    fig.subplots_adjust(left=.075,right=.935,top=.76,bottom=.22,wspace=.26)
    header(fig,'Token–accuracy trade-off')
    xs=[r['tokens'] for r in rows];ys=[r['accuracy'] for r in rows]
    dx=max(np.ptp(xs),50);dy=max(np.ptp(ys),.035)
    for ax in axes:
        ax.set(xlim=(min(xs)-.14*dx,max(xs)+.13*dx),ylim=(min(ys)-.25*dy,max(ys)+.26*dy),
               xlabel='Full generated tokens per question',ylabel='Answer accuracy')
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=1))
        ax.xaxis.set_major_locator(MaxNLocator(5));ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.grid(color='#d9e2e6',alpha=.6,lw=.6);ax.set_axisbelow(True)
    axes[0].set_title('A   Measured policies and batch mixtures',loc='left',weight='semibold',pad=12,size=11)
    axes[1].set_title('B   GPU cost inside measured support',loc='left',weight='semibold',pad=12,size=11)
    fixed=[r for r in rows if r['name'].startswith('Fixed_')]
    ours=[r for r in rows if r['name'].startswith('TailVoC_')]
    frontier(axes[0],fixed,FIXED);frontier(axes[0],ours,NEW)
    points=[dict(full_generated_tokens=r['tokens'],accuracy=r['accuracy'],gpu_usd_per_query=r['gpu_usd_per_1000']/1000) for r in rows]
    try:
        v=vertices(points)
        xx,yy=np.meshgrid(np.linspace(min(xs),max(xs),180),np.linspace(min(ys),max(ys),160))
        z,_=interpolate(v,np.column_stack((xx.ravel(),yy.ravel())))
        zz=np.ma.masked_invalid(z.reshape(xx.shape))
        if not np.ptp(v[:,2])>1e-8:raise ValueError('Constant clock')
        levels=np.linspace(v[:,2].min(),v[:,2].max(),12)
        fill=axes[1].contourf(xx,yy,zz,levels=levels,cmap='Blues',alpha=.86)
        axes[1].contour(xx,yy,zz,levels=levels[1:-1],colors='#356092',linewidths=.55,alpha=.8)
        d=fig.add_axes([.956,.24,.011,.46])
        cbar=fig.colorbar(fill,cax=d,ticks=levels[::3]);cbar.ax.tick_params(labelsize=7)
        cbar.ax.set_title('$ / 1k',size=8,pad=7)
    except ValueError:
        axes[1].text(.02,.03,'Insufficient two-dimensional support',transform=axes[1].transAxes,size=8)
    frontier(axes[1],fixed,FIXED);frontier(axes[1],ours,NEW)
    for ax in axes:
        for r in rows:
            _,color,marker=style(r['name'])
            ax.scatter(r['tokens'],r['accuracy'],s=62 if r['name'] in (NEW_PRIMARY,REFERENCE) else 43,
                       marker=marker,color=color,edgecolor='white',lw=1,zorder=4)
    label_points(axes[0],rows)
    handles=[Line2D([0],[0],color=FIXED,marker='s',lw=1.8,label='Fixed-budget controls'),
             Line2D([0],[0],color=OLD,marker='D',lw=0,label='Original token 0.04'),
             Line2D([0],[0],color=NEW,marker='o',lw=1.8,label='Tail-aware VoC')]
    fig.legend(handles=handles,loc='lower left',bbox_to_anchor=(.066,.079),ncol=3,frameon=False,handlelength=1.8)
    fig.text(.075,.049,'Each marker is a physical run on the same questions. Lines show attainable sample mixtures. Shading interpolates measured GPU dollars per 1,000 questions.',size=8,color='#526775')
    save_figure(fig,directory/'01-tradeoff-and-measured-cost');plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12.4,5.05),gridspec_kw={'width_ratios':[1.2,1]})
    fig.subplots_adjust(left=.075,right=.96,top=.74,bottom=.23,wspace=.47)
    header(fig,'What changed in the slow batches?')
    axes[0].set_title('A   Physical wall time for each matched batch',loc='left',weight='semibold',pad=12,size=11)
    for name in (REFERENCE,ORIGINAL,NEW_PRIMARY):
        rec=[r for r in batches if r['name']==name]
        label,col,marker=style(name)
        axes[0].plot([int(r['block'])+1 for r in rec],[float(r['wall_s']) for r in rec],marker=marker,ms=4.5,lw=1.3,color=col,label=label)
    axes[0].set(xlabel='Matched eight-question batch',ylabel='End-to-end batch time (seconds)')
    axes[0].xaxis.set_major_locator(MaxNLocator(8,integer=True));axes[0].grid(axis='y',color='#d9e2e6',lw=.7)
    axes[0].legend(loc='lower left',bbox_to_anchor=(-.03,-.34),frameon=False,ncol=3,fontsize=8)
    ax=axes[1];ax.set_title('B   Primary VoC compared with Fixed384',loc='left',weight='semibold',pad=12,size=11)
    ax.axvline(0,color='#778b99',ls='--',lw=1)
    for y,metric in enumerate(('tokens_saved_percent','batch_time_saved_percent','latency_saved_percent','p95_batch_saved_percent')):
        m=data['direct'][REFERENCE][metric];lo,hi=m['bootstrap_95'];value=m['value']
        ax.plot([lo,hi],[y,y],color='#aa8390',lw=2);ax.scatter(value,y,color=NEW,s=40,zorder=3)
    ax.set_yticks(range(4),['Tokens saved','Mean batch time saved','Response time saved','P95 batch time saved'],fontsize=8)
    ax.invert_yaxis();ax.set_ylim(3.6,-.6);ax.set_xlabel('Percentage saved relative to Fixed384')
    ax.xaxis.set_major_locator(MaxNLocator(5));ax.grid(axis='x',color='#d9e2e6',lw=.7)
    fig.text(.075,.043,f"Every measured batch is retained. Intervals resample the {data['paired_blocks']} common batches together. Positive values indicate savings.",size=8,color='#526775')
    save_figure(fig,directory/'02-batch-tail');plt.close(fig)

    # Here the two coordinates are resource ceilings. Values come from attainable
    # whole-batch mixtures, independently of the descriptive cost interpolation above.
    fig,axes=plt.subplots(1,3,figsize=(13.5,5.8))
    fig.subplots_adjust(left=.072,right=.975,top=.73,bottom=.27,wspace=.3)
    header(fig,'Accuracy under two resource caps')
    times=[r['batch_mean_s'] for r in rows]
    if np.ptp(xs)==0 or np.ptp(times)==0:
        tx=np.linspace(min(xs)-1,max(xs)+1,140)
        wy=np.linspace(min(times)-.1,max(times)+.1,125)
    else:
        tx=np.linspace(min(xs),max(xs),140);wy=np.linspace(min(times),max(times),125)
    xg,yg=np.meshgrid(tx,wy)
    def surface(policies):
        def matrix(key):
            return np.broadcast_to(np.asarray([r[key] for r in policies])[:,None],(len(policies),xg.size))
        ans=joint_envelope(matrix('tokens'),matrix('batch_mean_s'),matrix('accuracy'),xg.ravel(),yg.ravel())
        return ans.reshape(xg.shape)*100
    fixed_z,new_z=surface(fixed),surface(ours);effect=new_z-fixed_z
    observed=np.r_[fixed_z[np.isfinite(fixed_z)],new_z[np.isfinite(new_z)]]
    lo,hi=observed.min(),observed.max()
    if hi-lo<.3:lo-=.3;hi+=.3
    dev=np.max(np.abs(effect[np.isfinite(effect)]),initial=.5)
    ref=next(r for r in rows if r['name']==REFERENCE)
    for i,(ax,z,title,policies) in enumerate(zip(axes,(fixed_z,new_z,effect),
            ('A   Fixed-budget controls','B   Tail-aware VoC','C   VoC minus fixed frontier'),(fixed,ours,[]))):
        ax.set_facecolor('#edf0f2')
        scale=Normalize(lo,hi) if i<2 else Normalize(-dev,dev)
        levels=np.linspace(scale.vmin,scale.vmax,31)
        colors='Blues' if i<2 else 'RdBu'
        field=ax.pcolormesh(xg,yg,np.ma.masked_invalid(z),norm=scale,cmap=colors,shading='auto',rasterized=True)
        finite=z[np.isfinite(z)]
        if finite.size:
            interior=[c for c in levels[::5] if finite.min()+1e-4<c<finite.max()-1e-4]
            if interior:
                ax.contour(xg,yg,np.ma.masked_invalid(z),levels=interior,linewidths=.55,colors='#465e72',alpha=.55)
        for r in policies:
            _,color,shape=style(r['name'])
            ax.scatter(r['tokens'],r['batch_mean_s'],marker=shape,s=33,c=color,edgecolors='white',lw=.8,zorder=5,clip_on=False)
        ax.scatter(ref['tokens'],ref['batch_mean_s'],s=65,facecolor='none',edgecolor='#181c1f',marker='o',lw=1.4,zorder=6,clip_on=False)
        ax.set_title(title,loc='left',fontsize=11,pad=12,weight='semibold')
        ax.set_xlabel('Mean full tokens per question');ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        if i==0:ax.set_ylabel('Mean batch-time cap (seconds)')
        if i in (1,2):
            bounds=[.118,.147,.43,.018] if i==1 else [.726,.147,.222,.018]
            bar=fig.colorbar(field,cax=fig.add_axes(bounds),orientation='horizontal')
            bar.ax.xaxis.set_major_locator(MaxNLocator(5))
            bar.set_label('Attainable sample accuracy (%)' if i==1 else 'Accuracy difference (pp)',size=8)
    fig.text(.073,.055,'Gray denotes infeasible caps. Dots are measured policies. Rings mark the two caps set by Fixed384. Grid values are expected whole-batch mixtures.',size=8,color='#526775')
    save_figure(fig,directory/'03-joint-resource-caps');plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['development','confirmation'])
    a=p.parse_args()
    for phase in (('dev64',) if a.stage=='development' else ('test512','repeat128')):
        draw(a.stage,phase)
