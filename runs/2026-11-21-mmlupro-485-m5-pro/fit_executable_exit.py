"""Calibrate acceptance of scored executable traces on disjoint development families."""
from fractions import Fraction
import json
from pathlib import Path
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from audit_archived_prefix_allocation import groups
from collect_sciq_word_reviews import register
from freeze_margin_stop import report
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy


def features(rows):
    v=np.asarray([[r['score'],r['similarity'],np.log1p(r['support']),r['length']/64] for r in rows])
    return np.c_[v,v[:,:2]-v[:,:2].max(axis=0),np.full(len(rows),len(set(r['index'] for r in rows))/5)]


def fit(x,y,w):
    scaler=StandardScaler().fit(x,sample_weight=w)
    z=scaler.transform(x)
    clf=LogisticRegression(C=.5,max_iter=500).fit(z,y,sample_weight=w)
    return dict(mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),coef=clf.coef_[0].tolist(),bias=float(clf.intercept_[0]))


def apply(model,x):
    z=(x-model['mean'])/model['scale']
    return z@np.asarray(model['coef'])+model['bias']


def evaluate(ids,seeds,candidates,rank,cut,ref,native):
    n=len(ids);actual=np.array([[native[k,s] for k in ids] for s in seeds]);ref=np.array([[ref[k,s] for k in ids] for s in seeds])
    adopted=[];acc=[];paid=0;attempts=0
    for i,k in enumerate(ids):
        if k not in candidates:continue
        row=candidates[k];cost=row['query']+row['submitted'];paid+=cost;actual[:,i,2]+=cost
        if k not in rank:continue
        j,confidence=rank[k]
        v=row['candidates'][j];attempts+=1
        # Scorer inputs already contain each trace. Conservatively bill the winning trace as emitted even if discarded.
        g=v['length'];actual[:,i,1:]+=g
        if confidence<cut:continue
        hit=row['answers'][j];emit=g+row['emit'][v['index']]
        actual[:,i]=[hit,emit,emit+cost+row['query']]
        adopted.append(i);acc.append(hit)
    return actual,ref,dict(scored=attempts,adopted=len(adopted),correct=sum(acc),scoring_inputs_and_query=paid)


def run(root):
    p=study_dir(root);mix=p/'mixed-budget';extra=mix/'extra-source';out=extra/'expression-adapter/executable'
    pre=register(out/'FIT_REGISTRATION.json',dict(code=hash_file(Path(__file__)),measure=hash_file(out/'REGISTRATION.json'),
        scope='Train weighted logistic regression on exact checked candidate traces (equal mass per question), include score under frozen adapter, lexical support and trace length. Grouped five-fold predictions on source calibrate acceptance threshold: minimize excess over half generation and total baseline, maximize worst-seed correct delta. Compare maximum lexical similarity and normalized adapter likelihood. Keep trusted branch; after abstention use cap448. Charge lookup even when empty; charge shared cached prefill/padded forced inputs and chosen trace emitted even if later rejected. Choose rank and cutoff on source, freeze, apply once to prior 351. Also report candidate pool ceiling.'))
    sy=read(extra/'REGISTRATION.json')['seeds'];data={r['id']:r for r in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    results={};freeze=None;fixed=None;diagnostics={}
    for panel in ('source','transfer'):
        measured=read(out/(panel.upper()+'.json'));hard=measured['ids'];candidates={}
        for name,h in measured['receipts'].items():
            f=out/name;assert hash_file(f)==h;candidates.update(read(f)['rows'])
        ref={};native={}
        if panel=='source':
            plan=read(extra/'REGISTRATION.json');ids=plan['hard']+plan['trusted']
            for name,h in read(extra/'SOURCE.json')['receipts'].items():
                f=extra/name;assert hash_file(f)==h;s=int(f.stem.split('-')[-1])
                for k,r in read(f)['rows'].items():ref[k,s]=r['actions']['original'];native[k,s]=r['actions']['448']
        else:
            ids=read(mix/'REGISTRATION.json')['order'];site=root.parents[1]/'research-site-handoff/voc/assets/replays/mixed-budget/index.html'
            payload=json.loads(site.read_text().split('<script type="application/json" id="data">',1)[1].split('</script>',1)[0])
            assert payload['receipt']==hash_file(mix/'margin/SOURCE.json')
            for row in payload['items']:
                for s in sy:
                    r=row['seeds'][str(s)];ref[row['id'],s]=r['original'];native[row['id'],s]=r['caps']['448']['value']
        x=[];y=[];w=[];owner=[];slices={};_,fold=groups(hard,data)
        ranks={name:{} for name in ('lexical','neural','learned')}
        for i,k in enumerate(hard):
            r=candidates[k];items=r['candidates']
            if not items:continue
            opts=data[k]['question'].rsplit(' Answer choices are ',1)[1].removesuffix('. Give the numerical value.').split(', ')
            labels=[int(Fraction(opts[v['index']])==Fraction(data[k]['answer'])) for v in items];r['answers']=labels
            slices[k]=slice(len(x),len(x)+len(items));x.extend(features(items));y.extend(labels);w.extend([1/len(items)]*len(items));owner.extend([i]*len(items))
            for label,field in [('lexical','similarity'),('neural','score')]:
                vals=np.array([v[field] for v in items]);j=int(vals.argmax());ranks[label][k]=(j,float(vals[j]))
        x,y,w,owner=map(np.asarray,(x,y,w,owner));scores=np.zeros(len(x))
        if panel=='source':
            for f in range(5):
                tr=fold[owner]!=f;scores[~tr]=apply(fit(x[tr],y[tr],w[tr]),x[~tr])
            complete=fit(x,y,w)
        else:scores=apply(fixed['model'],x)
        for k,sl in slices.items():
            local=scores[sl];j=int(local.argmax());ranks['learned'][k]=(j,float(local[j]))
        diagnostics[panel]={}
        for name,ranking in ranks.items():
            diagnostics[panel][name]=sum(candidates[k]['answers'][j] for k,(j,_) in ranking.items())
        if panel=='source':
            best=None
            for name,ranking in ranks.items():
                for cut in np.r_[1e10,np.unique([v[1] for v in ranking.values()])]:
                    ca,co,info=evaluate(ids,sy,candidates,ranking,cut,ref,native);a=ca.sum(axis=1);b=co.sum(axis=1)
                    rank=(max(0,(2*a[:,1]/b[:,1]).max()-1,(a[:,2]/b[:,2]).max()-1),-min(a[:,0]-b[:,0]),-sum(a[:,0]),sum(a[:,1]))
                    if best is None or rank<best[0]:best=(rank,name,float(cut))
            _,name,cut=best
            fixed=dict(registration=pre,measure=hash_file(out/'SOURCE.json'),ranker=name,threshold=cut,model=complete)
            freeze=register(out/'FROZEN.json',fixed);fixed=read(out/'FROZEN.json')
        ca,co,info=evaluate(ids,sy,candidates,ranks[fixed['ranker']],fixed['threshold'],ref,native)
        results[panel]=dict(result=report(ca,co),cost=info,correct_present=measured['correct_present'],
            covered=measured['covered'],hard=len(hard))
    atomic(out/'AUDIT.json',dict(registration=pre,frozen=freeze,seeds=sy,source_only=True,panels=results,unthresholded_correct=diagnostics))
    print(fixed['ranker'],fixed['threshold'],results,flush=True)


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
