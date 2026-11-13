"""Prepared representation-learning candidate; never allocates a cloud GPU.

The acting solver stays frozen. A separate value encoder predicts STOP success,
conditional repair/harm and full action lengths. This candidate is not the
model executing in the registered dense-stop study.
"""
from pathlib import Path
import gc,json,random,time
import numpy as np
from scipy.special import expit
from scripts.audit_compare_study import digest,require
from scripts.dense_stop_design import ACTIONS,ENCODER
from scripts.joint_actions_v2 import ACTION_IDS,SPECS
from scripts.lora_value_math import numeric,dense_head
from voc_controller.state import State

SCHEMA='paired_repair_lora_v1'
LONG_ACTIONS=(*ACTIONS,'CONTINUE1536')
RATE_COORDS=((0,0),(1,0),(2,0),(3,0),(4,0),(5,0),(5,1))


def torch_values(raw,actions=ACTIONS):
    import torch
    from torch.nn import functional as F
    require(tuple(actions) in (ACTIONS,LONG_ACTIONS),'Unknown repair action menu')
    r=torch.stack([raw[:,i,j] for i,j in RATE_COORDS[:2*len(actions)-1]],dim=1).sigmoid();p0=r[:,0]
    q=torch.stack([p0,*[(1-p0)*r[:,2*j-1]+p0*(1-r[:,2*j]) for j in range(1,len(actions))]],dim=1)
    # Cost slots0,1,2 correspond to STOP/CONTINUE128/CONTINUE512; logit roles
    # are separate. No reference-logit decomposition is used by this schema.
    return q,F.softplus(raw[:,:len(actions),1:])


def decode(raw,actions=ACTIONS):
    raw=np.asarray(raw,float);require(raw.shape==(6,3) and np.isfinite(raw).all(),'Invalid repair logits')
    require(tuple(actions) in (ACTIONS,LONG_ACTIONS),'Unknown portable action menu')
    rates=expit([raw[i,j] for i,j in RATE_COORDS[:2*len(actions)-1]]);p0=rates[0]
    q=[p0,*[(1-p0)*rates[2*j-1]+p0*(1-rates[2*j]) for j in range(1,len(actions))]]
    costs=np.logaddexp(0,raw[:len(actions),1:]);rows={}
    for a in ACTION_IDS:
        if a in actions:
            j=actions.index(a);budget=SPECS[a][1]
            rows[a]=dict(probability=float(q[j]),gain_over_stop=0. if j==0 else float(q[j]-p0),
                action_tokens=float(np.clip(np.expm1(np.clip(costs[j,0],0,4))*1024,1,4096+budget)),
                submitted_tokens=float(np.clip(np.expm1(np.clip(costs[j,1],0,5))*1024,1,32768)),
                inference_calls=1. if j==0 else 2.,tool_calls=0.)
            if j:rows[a].update(conditional_repair_probability=float(rates[2*j-1]),conditional_harm_probability=float(rates[2*j]))
        else:
            # Compatibility placeholders are never eligible in this controller.
            # Historical six-action resource fitting must explicitly replace
            # them with the saved frozen-prior forecasts for those actions.
            rows[a]=dict(probability=float(p0),gain_over_stop=0.,action_tokens=1.,submitted_tokens=1.,
                inference_calls=1.,tool_calls=0.,unavailable_in_this_controller=True)
    return rows


def loss(raw,target,mask,weight,counts):
    """Weighted marginal BCE + observed conditional-binomial NLL +0.1 cost Huber."""
    import torch
    from torch.nn import functional as F
    actions=ACTIONS if target.shape[1]==3 else LONG_ACTIONS
    require(target.shape[1]==len(actions),'Unknown conditional target width')
    q,cost=torch_values(raw,actions);w=weight[:,None]*mask.float()
    marginal=(F.binary_cross_entropy(q.clamp(1e-6,1-1e-6),target[:,:,0],reduction='none')*w).sum()/w.sum().clamp_min(1)
    lengths=(F.smooth_l1_loss(cost,target[:,:,1:],reduction='none').mean(-1)*w).sum()/w.sum().clamp_min(1)
    # Counts are[repair trials,repair successes,harm trials,harm successes].
    # Old aggregate-only rows have zero conditional trials and contribute
    # exclusively through their real marginal observations above.
    width=2*(len(actions)-1);z=torch.stack([raw[:,i,j] for i,j in RATE_COORDS[1:width+1]],dim=1)
    trials=counts[:,:,[0,2]].reshape(-1,width);success=counts[:,:,[1,3]].reshape(-1,width)
    cw=weight[:,None];joint=((trials*F.softplus(z)-success*z)*cw).sum()/(trials*cw).sum().clamp_min(1)
    total=marginal+joint+.1*lengths
    return total,dict(marginal=float(marginal.detach()),conditional=float(joint.detach()),cost=float(lengths.detach()))


def targets(items,conditional,old_count,actions=ACTIONS):
    y=np.zeros((len(items),len(actions),3),np.float32);mask=np.zeros((len(items),len(actions)),bool);counts=np.zeros((len(items),len(actions)-1,4),np.float32)
    for i,r in enumerate(items):
        for j,a in enumerate(actions):
            if a not in r['observed']:continue
            y[i,j]=r['observed'][a];y[i,j,1:]=np.log1p(y[i,j,1:]);mask[i,j]=True
        c=conditional[i]
        for j,a in enumerate(actions[1:]):
            if a in c:counts[i,j]=[c[a][k] for k in ('repair_trials','repair_successes','harm_trials','harm_successes')]
    return y,mask,counts


def predict_record(record,states,hidden):
    require(record['schema']==SCHEMA and tuple(record['allowed_actions']) in (ACTIONS,LONG_ACTIONS),'Changed repair model')
    result=[]
    for state,h in zip(states,hidden):
        s=State.from_dict(state) if isinstance(state,dict) else state
        x=np.clip((numeric(s)-record['numeric_mean'])/record['numeric_scale'],-6,6)
        result.append(decode(dense_head(record['value_head'],h,x),tuple(record['allowed_actions'])))
    return result


def train_one(items,conditional,ids,output,old_count=896,epochs=4,seed=542,deadline=None,actions=ACTIONS):
    import torch
    from torch.nn import functional as F
    from safetensors.torch import load_file,save_file
    from scripts.lora_value_controller import Controller,load_base,batch_inputs,export_head,MODEL,REVISION
    output=Path(output);output.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    require(torch.cuda.is_available() and len(items)==len(conditional),'Require separately allocated GPU and actual paired labels')
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);np.random.seed(seed);random.seed(seed)
    net=Controller(load_base());warm=load_file(str(ENCODER/'adapter_and_head.safetensors'),device='cuda')
    warm={k:v for k,v in warm.items() if not k.startswith('head.linear2.')}
    require(all(k in dict(net.named_parameters()) for k in warm),'Unexpected warm-start parameter')
    net.load_state_dict(warm,strict=False)
    y,mask,counts=targets(items,conditional,old_count,actions);weight=np.where(np.arange(len(items))<old_count,.25,1.).astype(np.float32)
    numeric_rows=np.array([numeric(State.from_dict(items[i]['state'])) for i in ids]);mean=numeric_rows.mean(0);scale=numeric_rows.std(0);scale[scale<1e-6]=1
    with torch.no_grad():
        net.head.linear2.weight.zero_();bias=np.zeros((6,3));p0=np.average(y[ids,0,0],weights=weight[ids])
        bias[0,0]=np.log(np.clip(p0,.01,.99)/(1-np.clip(p0,.01,.99)))
        c=(counts[ids]*weight[ids,None,None]).sum(0)
        for j in range(len(actions)-1):
            for offset,(trials,successes) in enumerate(((0,1),(2,3))):
                p=(c[j,successes]+.5)/(c[j,trials]+1);i,k=RATE_COORDS[1+2*j+offset];bias[i,k]=np.log(p/(1-p))
        for j in range(len(actions)):
            eligible=[i for i in ids if mask[i,j]];v=np.average(y[eligible,j,1:],axis=0,weights=weight[eligible])
            bias[j,1:]=np.log(np.expm1(np.clip(v,.01,20)))
        net.head.linear2.bias.copy_(torch.tensor(bias.reshape(-1),device='cuda',dtype=torch.float32))
    parameters=[(n,p) for n,p in net.named_parameters() if p.requires_grad]
    require(all('.lora_' in n or n.startswith('head.') for n,p in parameters),'Optimizer includes acting/base weights')
    optimizer=torch.optim.AdamW([dict(params=[p for n,p in parameters if '.lora_' in n],lr=1e-4),
        dict(params=[p for n,p in parameters if n.startswith('head.')],lr=5e-4)],weight_decay=.01)
    rng=np.random.default_rng(seed);history=[]
    for epoch in range(epochs):
        net.train();order=np.array(ids)[rng.permutation(len(ids))];losses=[]
        for start in range(0,len(order),8):
            require(deadline is None or time.time()<deadline,'Protected repair fitting deadline')
            selected=order[start:start+8].tolist();raw,_=net(*batch_inputs(items,selected,mean,scale,'cuda'))
            value,parts=loss(raw,torch.tensor(y[selected],device='cuda'),torch.tensor(mask[selected],device='cuda'),
                torch.tensor(weight[selected],device='cuda'),torch.tensor(counts[selected],device='cuda'))
            require(bool(torch.isfinite(value)),'Nonfinite repair objective');optimizer.zero_grad(set_to_none=True);value.backward()
            torch.nn.utils.clip_grad_norm_([p for n,p in parameters],1.,error_if_nonfinite=True);optimizer.step();losses.append(float(value.detach()))
        row=dict(epoch=epoch+1,loss=float(np.mean(losses)),steps=len(losses),elapsed_seconds=time.perf_counter()-started);history.append(row);print(json.dumps(row),flush=True)
    net.eval();require(all(not p.requires_grad and p.grad is None for n,p in net.base.named_parameters() if '.lora_' not in n),'Frozen base received gradients')
    save_file({n:p.detach().float().cpu().contiguous() for n,p in parameters},str(output/'adapter_and_head.safetensors'))
    record=dict(schema=SCHEMA,model_id=MODEL,revision=REVISION,rank=8,alpha=16.,allowed_actions=list(actions),
        raw_probability_coordinates=[list(c) for c in RATE_COORDS[:2*len(actions)-1]],raw_cost_slots=list(actions),numeric_mean=mean.tolist(),numeric_scale=scale.tolist(),
        value_head=export_head(net.head),acting_reasoner_modified=False,frozen_base_gradients_absent=True,
        old_aggregate_joint_outcomes_imputed=False,old_question_weight=.25,epochs=epochs,seed=seed,history=history,
        training_question_ids=[items[i]['state']['problem_id'] for i in ids],training_questions=[items[i]['question_key'] for i in ids],
        actual_conditional_question_ids=[items[i]['state']['problem_id'] for i in ids if counts[i].sum()>0],
        trainable_parameters=sum(p.numel() for n,p in parameters),training_loss=loss.__doc__,
        warm_start_weights_sha256=digest(ENCODER/'adapter_and_head.safetensors'),adapter_and_head_sha256=digest(output/'adapter_and_head.safetensors'),
        source_sha256=digest(__file__),wall_seconds=time.perf_counter()-started)
    (output/'controller.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n');return net,record


def predict_items(net,record,items,ids):
    import torch
    from scripts.lora_value_controller import batch_inputs
    net.eval();values={};vectors=[]
    for start in range(0,len(ids),8):
        selected=ids[start:start+8]
        with torch.inference_mode():raw,h=net(*batch_inputs(items,selected,np.array(record['numeric_mean']),np.array(record['numeric_scale']),'cuda'))
        # Avoid relying on Torch's optional NumPy bridge in local validation.
        raw=np.asarray(raw.float().cpu().tolist());h=np.asarray(h.float().cpu().tolist(),np.float32);vectors.extend(h)
        portable=predict_record(record,[items[i]['state'] for i in selected],h)
        for i,v,reference in zip(selected,portable,raw):
            native=decode(reference,tuple(record['allowed_actions']))
            for a in record['allowed_actions']:
                require(abs(v[a]['probability']-native[a]['probability'])<1e-5
                    and np.allclose([v[a][k] for k in ('action_tokens','submitted_tokens')],[native[a][k] for k in ('action_tokens','submitted_tokens')],rtol=3e-5,atol=1e-4),'Portable repair head differs from Torch forward')
            values[items[i]['state']['problem_id']]=v
    return values,np.asarray(vectors,np.float32)


def load(path):
    import torch
    from safetensors.torch import load_file
    from scripts.lora_value_controller import Controller,load_base
    path=Path(path);record=json.loads((path/'controller.json').read_text())
    require(record['schema']==SCHEMA and digest(path/'adapter_and_head.safetensors')==record['adapter_and_head_sha256'],'Changed paired-repair weights')
    net=Controller(load_base());weights=load_file(str(path/'adapter_and_head.safetensors'),device='cuda')
    require(set(weights)=={n for n,p in net.named_parameters() if p.requires_grad},'Missing repair parameter')
    net.load_state_dict(weights,strict=False);net.requires_grad_(False);net.eval();return net,record
