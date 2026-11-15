"""Display the frozen trajectory screen, including its unsuccessful nested gate."""
from pathlib import Path
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
from scripts import draw_evidence_atlas as a


def main():
    a.setup()
    out=Path('artifacts/trajectory-signal-results-20261115')
    d=json.loads((out/'DIAGNOSTIC.json').read_text())
    baseline=next(x['gain_mse'] for x in d['candidates'] if x['representation']=='constant')
    reps=['last','mean','last_mean','trajectory']; alphas=[.1,1.,10.,100.]
    vals=np.array([[next(x['gain_mse'] for x in d['candidates'] if x['representation']==r and x['alpha']==al) for al in alphas] for r in reps])
    improvement=100*(1-vals/baseline)
    fig=a.canvas('Richer prefix features do not clear the training gate',
                 '512 exact saved prefixes  /  17 frozen candidates  /  no new answers or validation',3.65)
    ax=fig.add_axes([.18,.25,.42,.49]);ax.set_axis_off()
    cmap=LinearSegmentedColormap.from_list('cost_of_flexibility',['#B85F60','#F3E9E7','#F5F8FA'])
    norm=Normalize(vmin=min(-1,float(improvement.min())),vmax=.1)
    for i,r in enumerate(reps):
        for j,al in enumerate(alphas):
            value=float(improvement[i,j])
            ax.add_patch(Rectangle((j,i),.96,.9,facecolor=cmap(norm(value)),edgecolor='white',lw=.6))
            ax.text(j+.48,i+.45,f'{value:+.3f}%',ha='center',va='center',fontsize=7.5,
                    color='white' if value < -15 else a.INK)
        ax.text(-.12,i+.45,['Last token','Prefix mean','Last + mean','Trajectory'][i],ha='right',va='center',fontsize=7.7)
    for j,al in enumerate(alphas):ax.text(j+.48,-.14,f'{al:g}',ha='center',va='bottom',fontsize=7.6)
    ax.set(xlim=(-.02,4),ylim=(4,-.45))
    a.text(fig,.18,.792,'a   Full-data cross-validation grid',size=8.4,weight='bold')
    a.text(fig,.18,.206,'Relative gain-MSE improvement vs constant; higher is better.',size=7.0,color=a.MUTED)
    a.text(fig,.18,.166,'Column headers: ridge penalty. This grid selects the final fit.',size=7.0,color=a.MUTED)
    a.text(fig,.665,.792,'b   Nested selection audit',size=8.4,weight='bold')
    a.box(fig,.65,.465,.327,.26,fc='#F6ECEA')
    a.text(fig,.675,.667,'Training gate: not passed',size=8.6,color=a.CORAL,weight='bold')
    a.text(fig,.675,.598,f"{100*d['cv_relative_gain_mse_improvement']:+.3f}%",size=18,weight='bold')
    a.text(fig,.675,.548,'Gain-MSE improvement; required ≥ 5%',size=7.0,color=a.MUTED)
    a.text(fig,.675,.495,f"Utility difference: {d['cv_utility_delta']:+.6f}",size=7.5)
    a.text(fig,.665,.397,'Outer-fold selections',size=8.1,weight='bold')
    for i,fold in enumerate(d['folds']):
        x=.665+i*.052;rep=fold['chosen']['representation']
        a.box(fig,x,.307,.044,.062,fc=a.GRAY if rep=='constant' else a.BLUE if rep=='last' else a.TEAL,radius=.004)
        a.text(fig,x+.022,.338,'C' if rep=='constant' else 'L' if rep=='last' else 'T',size=7.4,
               ha='center',va='center',color=a.INK if rep=='constant' else 'white',weight='bold')
    a.text(fig,.665,.262,'C  constant     L  last     T  trajectory',size=7.0,color=a.MUTED)
    a.text(fig,.665,.204,'Exact replay: maximum error 0.0',size=7.3,color=a.TEAL)
    a.note(fig,'Nested estimates evaluate the selection procedure on held-out training questions.\nThe tiny best value in the selection grid is not an independent improvement claim.')
    a.save(fig,out,'trajectory-screen',{'source_sha256':hashlib.sha256((out/'DIAGNOSTIC.json').read_bytes()).hexdigest(),
           'full_cv_improvement_percent':improvement.tolist(),'nested_improvement':d['cv_relative_gain_mse_improvement'],
           'nested_utility_delta':d['cv_utility_delta'],'gate_passed':False})
    (out/'FIGURE_QA.json').write_text(json.dumps(a.AUDIT,indent=2)+'\n')
    (out/'PLOTTED_DATA.json').write_text(json.dumps(a.RECORDS,indent=2)+'\n')
    assert not any(x['text_outside_canvas'] for x in a.AUDIT)


if __name__=='__main__':main()
