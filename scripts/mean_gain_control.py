"""Question-blind gain ablation; physical cost forecasts remain state-dependent."""
import numpy as np
from scripts.audit_compare_study import require
from scripts.transition_gain_head import ACTIONS


def fit(items,priors,hidden):
    require(len(items)==len(priors)==len(hidden) and len(items) in (192,256),'Wrong training ablation bank')
    heads={}
    for action in ACTIONS:
        rows=[r for r in items if action in r['observed']]
        require(len(rows)>=8,'No actual counterfactual labels for a mean gain')
        heads[action]=dict(gain=float(np.mean([r['observed'][action][0]-r['observed']['STOP'][0] for r in rows])),questions=len(rows))
    return dict(schema='mean_gain_cost_aware_control_v1',heads=heads,
        fitting_question_ids=[r['state']['problem_id'] for r in items],
        state_specific_gains=False,cost_and_stop_heads_frozen=True,
        marginal_probabilities_descriptive=True,planner_uses_direct_gain=True)


def predict(model,states,priors,serving_values,hidden):
    require(model['schema']=='mean_gain_cost_aware_control_v1'
        and len(states)==len(priors)==len(serving_values)==len(hidden),'Wrong mean-only control')
    out=[]
    for row in serving_values:
        new={a:dict(v) for a,v in row.items()};new['STOP']['gain_over_stop']=0.
        for action,head in model['heads'].items():
            new[action].update(gain_over_stop=head['gain'],probability=float(np.clip(row['STOP']['probability']+head['gain'],0,1)))
        out.append(new)
    return out
