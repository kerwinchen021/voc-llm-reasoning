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


def run(root):
    p=study_dir(root);extra=p/'mixed-budget/extra-source';e=extra/'expression-adapter';out=e/'batch-forecast';out.mkdir(exist_ok=True)
    stamp=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),exposed=hash_file(e/'reserved-transfer/AUDIT.json'),source=hash_file(extra/'SOURCE.json'),transfer=hash_file(extra/'TRANSFER.json'),
        scope='Forecast Original70 generation before native inference. Fit prompt-only ridge on 270 development questions with seed mean target, compare to source mean and trusted/nontrusted stratum means. Apply to previously exposed 351. Exclude the 175 transfer and formal; no evaluation labels used in predictors, no new controller. Estimate WAPE of 8-question budget forecasts on 100 fixed question-order permutations, paired across seeds, with true reference at evaluation.'))
    bank={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    output={}
    for panel in ('source','transfer'):
        d=load_panel(root,p,panel,bank);ids=d[0];ref=d[-1][:,:,1].astype(float)
        trust=set(read(extra/'REGISTRATION.json')['trusted'] if panel=='source' else read(p/'mixed-budget/REGISTRATION.json')['cheap'])
        x=np.array([features(bank[k]['question'],k in trust) for k in ids],float)
        if panel=='source':
            target=ref.mean(axis=0);mean=x.mean(axis=0);scale=x.std(axis=0);scale[scale<1e-8]=1
            model=Ridge(alpha=48.).fit((x-mean)/scale,target);avg=target.mean();strata=[target[x[:,0]==i].mean() for i in (0,1)]
        pred={'source_mean':np.full(len(ids),avg),'strata_mean':np.array(strata)[x[:,0].astype(int)],'prompt_ridge':np.maximum(1.,model.predict((x-mean)/scale))}
        rng=np.random.default_rng(103949);perms=[rng.permutation(len(ids)) for _ in range(100)]
        metrics={}
        for name,forecast in pred.items():
            error=np.zeros((2,100));over=np.zeros_like(error);tail=np.zeros_like(error)
            for j,ix in enumerate(perms):
                starts=np.arange(0,len(ids),8);actual=np.add.reduceat(ref[:,ix],starts,axis=1);estimated=np.add.reduceat(forecast[ix],starts)
                error[:,j]=np.abs(estimated-actual).sum(axis=1)/actual.sum(axis=1)
                over[:,j]=np.mean(estimated>actual,axis=1)
                tail[:,j]=np.quantile(actual/estimated,.10,axis=1)
            metrics[name]=dict(mean_batch_wape=error.mean(axis=1).tolist(),fraction_overpredict=over.mean(axis=1).tolist(),lower10_actual_over_prediction=tail.mean(axis=1).tolist(),full_actual=ref.sum(axis=1).astype(int).tolist(),full_estimate=float(forecast.sum()))
        output[panel]=metrics
    atomic(out/'AUDIT.json',dict(registration=stamp,seeds=[101971,101977],panels=output,fit_role='diagnostic cost forecast only',source_parameters=dict(mean=mean.tolist(),scale=scale.tolist(),coef=model.coef_.tolist(),bias=float(model.intercept_),constant=float(avg),strata=strata)))
    print(output['transfer'])


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
