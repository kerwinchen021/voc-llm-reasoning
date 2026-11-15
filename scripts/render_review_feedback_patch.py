"""Render two author-requested clarifications from unchanged recorded data.

No model selection or new experiment is performed. New versions require review.
"""
import json
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scripts.draw_evidence_atlas import ROOT,INK,MUTED,LINE,TEAL,BLUE,AMBER,CORAL,setup,save,AUDIT,RECORDS
from scripts.audit_compare_study import digest


def main():
    source=ROOT/'artifacts/figure-review-r2-20261115/PLOTTED_DATA.json'
    raw=json.loads(source.read_text());out=ROOT/'artifacts/figure-review-r3-20261115';out.mkdir(exist_ok=True);setup()
    r=raw['02-paired-contours'];x=np.array(r['prices'])*100;y=np.array(r['margins'])*100
    fig=plt.figure(figsize=(6.75,3.6))
    for i,(key,title,label,colors,levels) in enumerate([
        ('accuracy','a  Answer accuracy','Accuracy (%)',['#F3F5EC','#9ECFC1','#126C63'],[72,74,76,78,80]),
        ('full_tokens','b  Complete output cost','Full tokens / question',['#EFF3F8','#96B2CF','#2B507A'],[400,450,500,550])]):
        ax=fig.add_axes([.115+i*.47,.29,.345,.52]);z=np.array(r[key]);cmap=LinearSegmentedColormap.from_list(key,colors)
        im=ax.pcolormesh(x,y,z,shading='nearest',cmap=cmap)
        cs=ax.contour(x,y,z,levels=[v for v in levels if z.min()<v<z.max()],colors='white',linewidths=1)
        ax.clabel(cs,fmt='%d%%' if i==0 else '%d',fontsize=7.2)
        ax.scatter(15,0,s=48,marker='D',color=CORAL,edgecolors='white',lw=.9,zorder=5)
        ax.scatter(0,-4,s=85,marker='*',color=AMBER,edgecolors='white',lw=.8,zorder=6,clip_on=False)
        ax.set_title(title,loc='left',weight='bold',fontsize=9,pad=10)
        ax.set(xlim=(0,60),ylim=(-15,15),xticks=[0,15,30,45,60],yticks=[-15,-5,0,5,15],xlabel='Token penalty (pp / 1,024 tokens)',ylabel='Extra gain required to continue (pp)' if i==0 else '')
        ax.tick_params(labelsize=7,length=2)
        cb=fig.colorbar(im,cax=fig.add_axes([.115+i*.47,.10,.345,.035]),orientation='horizontal');cb.set_label(label,size=7.5,labelpad=2);cb.ax.tick_params(labelsize=7,length=2)
    fig.legend(handles=[Line2D([],[],marker='D',ls='',color=CORAL,label='Frozen VoC'),Line2D([],[],marker='*',ls='',color=AMBER,label='Frozen gain control')],loc='upper center',bbox_to_anchor=(.53,.98),ncol=2,frameon=False,fontsize=7.6)
    save(fig,out,'02-paired-contours',dict(**r,axis_units='Both parameters rescaled from probability to percentage points; every data cell unchanged.',white_lines='Equal observed values; boundary interpolation only.'))
    data=raw['matched']['frozen_recipes'];fig=plt.figure(figsize=(6.75,3.8));ax=fig.add_axes([.12,.19,.83,.73])
    ax.axvspan(0,3.5,ymin=5.5/12.5,ymax=1,color=TEAL,alpha=.06);ax.axvline(0,color=INK,lw=.85);ax.axhline(0,color=INK,lw=.85)
    # All eight frozen recipes share the same axes. Color/label encodes the original validation token target.
    cmap=LinearSegmentedColormap.from_list('budgets',['#90B8CD','#35698E','#075B61']);colors=cmap(np.linspace(0,1,8))
    offsets={450:(9,-12),500:(-27,10),550:(-29,10),600:(11,13),650:(18,7),700:(-35,0),750:(18,-8),800:(12,-13)}
    for r,col in zip(data,colors):
        q=r['accuracy_delta_pp'];t=r['tokens_saved_pct'];x,y=q['value'],t['value'];lo,hi=q['paired_95'];a,b=t['paired_95']
        ax.plot([lo,hi],[y,y],c=col,lw=.85,alpha=.48,zorder=2);ax.plot([x,x],[a,b],c=col,lw=.85,alpha=.48,zorder=2)
        ax.scatter(x,y,c=[col],s=50 if r['target']==600 else 34,marker='D' if r['target']==600 else 'o',edgecolors='white',lw=.8,zorder=5)
        ax.annotate(str(r['target']),(x,y),xytext=offsets[r['target']],textcoords='offset points',color=col,weight='bold',size=8,arrowprops=dict(arrowstyle='-',color=col,lw=.55))
    ax.set(xlim=(-3.5,3.5),ylim=(-5.5,7),xticks=[-3,-2,-1,0,1,2,3],yticks=[-4,-2,0,2,4,6],xlabel='Accuracy change vs. frozen baseline (pp)',ylabel='Full tokens saved vs. frozen baseline (%)')
    ax.grid(color=LINE,lw=.4,alpha=.45);ax.set_axisbelow(True);ax.tick_params(labelsize=7.5,length=2)
    ax.text(.98,.96,'Labels: validation token targets',transform=ax.transAxes,ha='right',va='top',size=7.4,color=MUTED)
    save(fig,out,'matched',dict(frozen_recipes=data,intervals='Separate pointwise paired 95% intervals; not joint confidence regions.',parameters_and_measurements_unchanged=True))
    for name,obj in [('PLOTTED_DATA',RECORDS),('FIGURE_QA',AUDIT)]: (out/(name+'.json')).write_text(json.dumps(obj,indent=2)+'\n')
    (out/'PROVENANCE.json').write_text(json.dumps({'created_utc':datetime.now(timezone.utc).isoformat(),'source_sha256':digest(source),'script_sha256':digest(Path(__file__)),'new_experiments':False,'approved':False,'changed_figures':[3,8]},indent=2)+'\n')
    print(json.dumps(AUDIT));assert not any(x['text_outside_canvas'] for x in AUDIT)
if __name__=='__main__':main()
