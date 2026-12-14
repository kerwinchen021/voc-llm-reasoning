"""Small CPU-only nonlinear gain/ranking prototype; frozen serving cost heads."""
from __future__ import annotations
import numpy as np
from scripts.advantage_head import inputs
from scripts.advantage_design import TRAIN_ACTIONS
from scripts.audit_compare_study import require

ACTIONS=tuple(a for a in TRAIN_ACTIONS if a!='STOP')


def features(states,priors,hidden):
    h=np.asarray(hidden,float)
    require(h.shape==(len(states),1024) and np.isfinite(h).all(),'Wrong causal frozen representation')
    h=(h-h.mean(1,keepdims=True))/np.maximum(h.std(1,keepdims=True),1e-6)
    # A fixed projection uses no held-out examples, outcomes or fitted PCA.
    projection=np.random.default_rng(20261112).standard_normal((1024,64))/np.sqrt(1024)
    return np.c_[inputs(states,priors),h@projection]


def network(dimension,width):
    import torch
    return torch.nn.Sequential(torch.nn.Linear(dimension,width),torch.nn.GELU(),
        torch.nn.Dropout(.2),torch.nn.Linear(width,len(ACTIONS)))


def fit(items,priors,hidden,width=32,decay=.01,rank_weight=0.,old_count=640,steps=400):
    import torch
    import torch.nn.functional as F
    require(len(items)==len(priors)==len(hidden) and len(items)>old_count
        and width in (32,64) and decay in (.01,.1) and rank_weight in (0.,.25)
        and steps==400,'Changed registered nonlinear grid')
    torch.set_num_threads(1);torch.manual_seed(20261112)
    x=features([r['state'] for r in items],priors,hidden);mean=x.mean(0);scale=x.std(0);scale[scale<1e-6]=1.
    x=torch.tensor(np.clip((x-mean)/scale,-6,6),dtype=torch.float32)
    baseline=torch.tensor([[v[a]['probability']-v['STOP']['probability'] for a in ACTIONS] for v in priors],dtype=torch.float32)
    target=np.zeros((len(items),len(ACTIONS)));mask=np.zeros_like(target)
    for i,r in enumerate(items):
        for j,a in enumerate(ACTIONS):
            if a in r['observed']:
                target[i,j]=r['observed'][a][0]-r['observed']['STOP'][0];mask[i,j]=1.
    require((mask.sum(0)>=24).all(),'An action lacks real paired labels')
    weight=np.ones((len(items),1));weight[:old_count]=.25
    weights=torch.tensor(weight*mask,dtype=torch.float32);target=torch.tensor(target,dtype=torch.float32)
    pair_y=torch.cat([torch.zeros((len(items),1)),target],dim=1)
    pair_mask=np.c_[np.ones(len(items)),mask]
    pair_valid=torch.tensor(weight[:,:,None]*pair_mask[:,:,None]*pair_mask[:,None,:]*np.triu(np.ones((5,5)),1),dtype=torch.float32)
    pair_diff=pair_y[:,:,None]-pair_y[:,None,:];pair_valid*=pair_diff.abs()
    net=network(x.shape[1],width)
    torch.nn.init.zeros_(net[-1].weight);torch.nn.init.zeros_(net[-1].bias)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=decay)
    history=[]
    for step in range(steps):
        net.train();opt.zero_grad();gain=baseline+.25*torch.tanh(net(x))
        regression=(((gain-target)**2)*weights).sum()/weights.sum()
        pair_p=torch.cat([torch.zeros((len(items),1)),gain],dim=1)
        delta=pair_p[:,:,None]-pair_p[:,None,:]
        ranking=(F.softplus(-pair_diff.sign()*delta/.2)*pair_valid).sum()/pair_valid.sum().clamp_min(1.)
        loss=regression+rank_weight*ranking
        require(bool(torch.isfinite(loss)),'Nonfinite training loss')
        loss.backward();opt.step()
        if step in (0,99,199,299,399):history.append(dict(step=step+1,loss=float(loss.detach()),regression=float(regression.detach()),ranking=float(ranking.detach())))
    return dict(schema='nonlinear_gain_ranking_development_v1',width=width,decay=decay,rank_weight=rank_weight,
        mean=mean.tolist(),scale=scale.tolist(),weights={k:v.detach().cpu().tolist() for k,v in net.state_dict().items()},
        steps=steps,seed=20261112,old_question_weight=.25,training_history=history,
        stop_probability_and_serving_cost_heads_frozen=True,extra_encoder_forwards=0,
        input_contains_action_outcomes=False,projection='Fixed Gaussian 1024-to64 seed20261112; no PCA fit')


def predict(model,states,priors,serving_values,hidden):
    import torch
    require(model['schema']=='nonlinear_gain_ranking_development_v1'
        and len(states)==len(priors)==len(serving_values)==len(hidden),'Wrong nonlinear gain head')
    torch.set_num_threads(1)
    x=np.clip((features(states,priors,hidden)-model['mean'])/model['scale'],-6,6)
    net=network(x.shape[1],model['width'])
    net.load_state_dict({k:torch.tensor(v,dtype=torch.float32) for k,v in model['weights'].items()});net.eval()
    # This Mac's older PyTorch lacks the NumPy2 tensor bridge. Lists preserve
    # the exact float32 outputs without changing the model or training rule.
    with torch.no_grad():correction=np.asarray((.25*torch.tanh(net(torch.tensor(x,dtype=torch.float32)))).tolist())
    result=[]
    for i,row in enumerate(serving_values):
        stop=row['STOP']['probability'];out={a:dict(v) for a,v in row.items()}
        out['STOP']['gain_over_stop']=0.
        for j,a in enumerate(ACTIONS):
            gain=float(np.clip(priors[i][a]['probability']-priors[i]['STOP']['probability']+correction[i,j],-stop,1-stop))
            out[a].update(gain_over_stop=gain,probability=stop+gain)
        require(all(0<=v['probability']<=1 for v in out.values()),'Incoherent predicted probability')
        require(all(out[a]['action_tokens']==row[a]['action_tokens'] and out[a]['submitted_tokens']==row[a]['submitted_tokens'] for a in row),'Serving cost estimate changed')
        result.append(out)
    return result
