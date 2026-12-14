"""Plot the primary speed study and its fixed-order diagnostic."""
import argparse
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


def draw_stable():
    folder = STUDY / 'stable-speed'
    results = json.loads((folder / 'RESULTS.json').read_text())
    metrics = {row['name']: row for row in results['measurements']}
    comparisons = results['comparisons']
    with (folder / 'batches.csv').open() as stream:
        batches = list(csv.DictReader(stream))

    ink, muted = '#20333d', '#526a77'
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': ink,
                         'axes.labelcolor': ink, 'svg.fonttype': 'none'})
    fig, (times, outcomes) = plt.subplots(1, 2, figsize=(12.6, 5.4),
                                         gridspec_kw={'width_ratios': [1.10, 1]})
    fig.subplots_adjust(left=.23, right=.975, top=.72, bottom=.245, wspace=.23)
    fig.text(.052, .935, 'Faster decoding with a fixed request order', size=18, weight='bold')
    fig.text(.053, .866, 'GSM8K  ·  first 64 of the original 128 questions  ·  eight matched batches  ·  one NVIDIA L4',
             size=10, color=muted)
    times.set_title('A   Seconds until all eight answers return', loc='left', size=11, weight='semibold', pad=15)
    methods = [('original/eager/Fixed384', 'Original eager · Fixed384', '#71828c'),
               ('stable/eager/Fixed384', 'Ordered eager · Fixed384', '#34597a'),
               ('stable/graph/Fixed384', 'Ordered graph · Fixed384', '#147e81'),
               ('stable/graph/QualityVoC', 'Ordered graph · VoC', '#a72d41')]
    max_value = max(float(row['wall_s']) for row in batches)
    for y, (name, label, color) in enumerate(methods):
        values = sorted(float(row['wall_s']) for row in batches if row['name'] == name)
        offsets = np.linspace(-.10, .10, len(values))
        times.scatter(values, y + offsets, color=color, s=19, alpha=.45, lw=0, zorder=2)
        mean = metrics[name]['mean_batch_s']
        times.plot(mean, y, '|', color=color, ms=18, mew=2.6, zorder=3)
        times.text(max_value*1.045, y, f'{mean:.2f} s', va='center', fontsize=9, color=color, weight='semibold')
    times.set(xlim=(0, max_value*1.23), ylim=(3.55, -.55), xlabel='Measured batch time (seconds)')
    times.set_yticks(range(4), [item[1] for item in methods], size=9.2)
    times.tick_params(axis='y', length=0, pad=8)
    times.xaxis.set_major_locator(MaxNLocator(5))
    times.set_axisbelow(True)
    times.grid(axis='x', color='#dfe7e9', linewidth=.7)
    for side in ('top', 'left', 'right'):
        times.spines[side].set_visible(False)
    times.spines['bottom'].set_color('#97a9b1')

    outcomes.set_title('B   Which answers changed?', loc='left', size=11, weight='semibold', pad=15)
    outcomes.set(xlim=(0, 1), ylim=(0, 1))
    outcomes.axis('off')
    outcomes.text(0, .96, 'Comparison', size=9, color=muted)
    for x, label in ((.69, 'Lost'), (.88, 'Gained')):
        outcomes.text(x, .96, label, ha='center', size=9, color=muted)
    rows = [('stable/graph/QualityVoC', 'stable/eager/Fixed384', 'Ordered VoC vs\nordered eager fixed'),
            ('stable/graph/QualityVoC', 'original/eager/Fixed384', 'Ordered VoC vs\noriginal eager fixed'),
            ('stable/graph/QualityVoC', 'stable/graph/Fixed384', 'Ordered VoC vs fixed\non the same graph'),
            ('stable/eager/Fixed384', 'original/eager/Fixed384', 'Ordered eager vs original\nwith Fixed384 on both')]
    for i, (candidate, reference, label) in enumerate(rows):
        y = .81 - i*.23
        pair = comparisons[f'{candidate} vs {reference}']
        outcomes.axhline(y+.10, color='#e0e8eb', linewidth=.8)
        outcomes.text(0, y, label, size=9, va='center', linespacing=1.22)
        outcomes.text(.69, y, str(pair['losses']), ha='center', va='center', size=15, weight='semibold', color='#a72d41')
        outcomes.text(.88, y, str(pair['wins']), ha='center', va='center', size=15, weight='semibold', color='#147e81')
    fig.text(.053, .099, 'Dots show the eight physical batches for each method. Vertical strokes and labels mark the mean.',
             color=muted, size=8.5)
    fig.text(.053, .054, 'Lost counts previously correct answers that became incorrect. This diagnostic reuses 64 questions from the main study.',
             color=muted, size=8.5)
    save_figure(fig, folder / '03-ordered-execution')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stable-only', action='store_true')
    args = parser.parse_args()
    if args.stable_only:
        draw_stable()
    else:
        draw()
