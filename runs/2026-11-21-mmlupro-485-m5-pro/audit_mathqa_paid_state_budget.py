"""Can a pre-generation budget forecast survive changes in batch composition and seed?"""
from pathlib import Path
import re
import sys
import json
import numpy as np
from sklearn.linear_model import Ridge
from collect_sciq_word_reviews import register
from fit_consecutive_numeric_reads import load_panel
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy


def features(q,trusted):
    stem,opts=q.rsplit(' Answer choices are ',1);words=re.findall(r'[a-z]+',stem.lower());nums=re.findall(r'\d+(?:\.\d+)?',stem)
    return [int(trusted),len(words),len(nums),len(opts),max([len(x) for x in nums]+[0]),stem.count('%'),stem.count('/'),stem.count('?'),
            *[int(w in words) for w in ('what','how','rate','average','ratio','time','speed','percent','probability','sum','remainder')]]


def state_features(text,action,opts):
    numeric=re.findall(r"[-+]?\d+(?:\.\d+)?",text)
    return [1,len(text),len(text.split()),len(numeric),len(set(numeric)),text.count("="),text.count("\n"),
            sum(token in opts for token in numeric),*[int(t in text.lower()) for t in ("answer","therefore","wait","check","thus")],
            *[int(action==a) for a in ("STOP","CONTINUE","VERIFY","RESTART")]]


def run(root):
    p=study_dir(root);extra=p/'mixed-budget/extra-source';e=extra/'expression-adapter';out=e/'batch-forecast/state';out.mkdir(exist_ok=True)
    stamp=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),exposed=hash_file(e/'reserved-transfer/AUDIT.json'),source=hash_file(extra/'SOURCE.json'),transfer=hash_file(extra/'TRANSFER.json'),
        scope='Compare prompt-only to observing the already purchased 256-token native state and known Q action among native fallback rows only. Never run a native checkpoint on programs or lexical direct exits for forecast. Fit prompt-only on source mean target of both seeds, paid-state on each seed with its own observed reference cost. Same 270→351 data and 100 paired batch permutations. No 175 or formal evaluation. Evaluation feature access from prior receipts; no unobserved native tail, labels, future costs or deployment change.'))
    bank={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    output={}
    for panel in ('source','transfer'):
        d=load_panel(root,p,panel,bank);ids=d[0];ref=d[-1][:,:,1].astype(float)
        trust=set(read(extra/'REGISTRATION.json')['trusted'] if panel=='source' else read(p/'mixed-budget/REGISTRATION.json')['cheap'])
        x=np.array([features(bank[k]['question'],k in trust) for k in ids],float)
        direct=set(trust);folder=e/'executable'
        threshold=read(folder/'FROZEN.json')['threshold']
        for name,h in read(folder/(panel.upper()+'.json'))['receipts'].items():
            f=folder/name;assert hash_file(f)==h
            for k,v in read(f)['rows'].items():
                if any(t['similarity']>=threshold for t in v['candidates']):direct.add(k)
        keys=set(ids)-direct;obs={}
        for name,h in read(legacy.OUTPUT/'AUDIT.json')['batch_hashes'].items():
            f=Path(name);assert hash_file(f)==h
            for v in read(f)['arms']['original70']['rows']:
                k=v['problem_id']
                if k in keys:
                    opts=bank[k]['question'].rsplit(' Answer choices are ',1)[1].split('. Give the numerical value.')[0].split(', ')
                    obs[k,v['seed']]=state_features(v['original_state']['text'],v['raw']['action'],opts)
        zeros=[0]*len(next(iter(obs.values())))
        xx=np.array([[list(x[i])+obs.get((k,seed),zeros) for i,k in enumerate(ids)] for seed in (101971,101977)])
        if panel=='source':
            target=ref.mean(axis=0);mean=x.mean(axis=0);scale=x.std(axis=0);scale[scale<1e-8]=1
            model=Ridge(alpha=48.).fit((x-mean)/scale,target);avg=target.mean();strata=[target[x[:,0]==i].mean() for i in (0,1)]
            sx=xx.reshape(-1,xx.shape[-1]);center=sx.mean(0);sd=sx.std(0);sd[sd<1e-8]=1
            state_model=Ridge(alpha=48.).fit((sx-center)/sd,ref.flatten())
        pred={'source_mean':np.full(len(ids),avg),'strata_mean':np.array(strata)[x[:,0].astype(int)],'prompt_ridge':np.maximum(1.,model.predict((x-mean)/scale))}
        conditional=np.maximum(1.,state_model.predict(((xx-center)/sd).reshape(-1,len(sd))).reshape(2,-1))
        pred['paid_state_ridge']=conditional
        rng=np.random.default_rng(103949);perms=[rng.permutation(len(ids)) for _ in range(100)]
        metrics={}
        for name,forecast in pred.items():
            error=np.zeros((2,100));over=np.zeros_like(error);tail=np.zeros_like(error)
            for j,ix in enumerate(perms):
                if forecast.ndim==1:forecast=np.tile(forecast,(2,1))
                starts=np.arange(0,len(ids),8);actual=np.add.reduceat(ref[:,ix],starts,axis=1);estimated=np.add.reduceat(forecast[:,ix],starts,axis=1)
                error[:,j]=np.abs(estimated-actual).sum(axis=1)/actual.sum(axis=1)
                over[:,j]=np.mean(estimated>actual,axis=1)
                tail[:,j]=np.quantile(actual/estimated,.10,axis=1)
            metrics[name]=dict(mean_batch_wape=error.mean(axis=1).tolist(),fraction_overpredict=over.mean(axis=1).tolist(),lower10_actual_over_prediction=tail.mean(axis=1).tolist(),full_actual=ref.sum(axis=1).astype(int).tolist(),full_estimate=forecast.sum(axis=1).tolist())
        output[panel]=metrics
    atomic(out/'AUDIT.json',dict(registration=stamp,seeds=[101971,101977],panels=output,fit_role='diagnostic cost forecast only',source_parameters=dict(mean=mean.tolist(),scale=scale.tolist(),coef=model.coef_.tolist(),bias=float(model.intercept_),state_mean=center.tolist(),state_scale=sd.tolist(),state_coef=state_model.coef_.tolist(),state_bias=float(state_model.intercept_),constant=float(avg),strata=strata)))
    print(output['transfer'])


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
