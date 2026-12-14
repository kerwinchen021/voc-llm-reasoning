"""Shrink unreliable state-specific gain forecasts toward held-out-training means."""
import numpy as np
from scripts.audit_compare_study import require
from scripts.transition_gain_head import ACTIONS


def reliability(x,y,mode):
    require(x.shape==y.shape and x.ndim==2 and x.shape[1]==4 and mode in ('global','per_action'),'Wrong shrink calibration')
    numerator=(x*y).sum(0);denominator=(x*x).sum(0)
    if mode=='global':numerator=np.full(4,numerator.sum());denominator=np.full(4,denominator.sum())
    return np.clip(np.divide(numerator,denominator,out=np.zeros(4),where=denominator>1e-12),0.,1.)


def fit(items,calibration_values,mode):
    require(len(items)==len(calibration_values) and len(items) in (192,256),'Wrong calibration question bank')
    truth=np.array([[r['observed'][a][0]-r['observed']['STOP'][0] for a in ACTIONS] for r in items])
    raw=np.array([[v[a]['gain_over_stop'] for a in ACTIONS] for v in calibration_values])
    mean=truth.mean(0);rho=reliability(raw-mean,truth-mean,mode)
    return dict(schema='cross_fitted_gain_shrink_v1',mode=mode,mean_gain=mean.tolist(),reliability=rho.tolist(),
        fitting_question_ids=[r['state']['problem_id'] for r in items],
        formula='mean_gain + reliability*(frozen_state_gain-mean_gain)',
        calibration_predictions_question_held_out=True,physical_cost_and_stop_heads_frozen=True)


def predict(model,serving_values):
    require(model['schema']=='cross_fitted_gain_shrink_v1','Wrong shrink model')
    out=[]
    for row in serving_values:
        new={a:dict(v) for a,v in row.items()};new['STOP']['gain_over_stop']=0.
        for j,a in enumerate(ACTIONS):
            mean=model['mean_gain'][j];gain=float(mean+model['reliability'][j]*(row[a]['gain_over_stop']-mean))
            new[a].update(gain_over_stop=gain,probability=float(np.clip(row['STOP']['probability']+gain,0,1)))
        out.append(new)
    return out
