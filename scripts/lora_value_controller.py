"""Train a separate small LoRA value encoder; the acting reasoner stays frozen.

Requires the already pinned GPU environment only. Importing or CPU self-testing
does not allocate a GPU or load language-model weights.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scripts.audit_compare_study import digest,require
from scripts.joint_actions_v2 import ACTION_IDS,REFERENCE
from scripts import lora_value_math as values
from voc_controller.state import State

MODEL='Qwen/Qwen3-0.6B'
REVISION='c1899de289a04d12100db370d81485cdf75e47ca'


class LoRALinear(nn.Module):
    def __init__(self,base,rank=8,alpha=16.,dropout=.05):
        super().__init__();self.base=base;self.base.requires_grad_(False)
        self.lora_A=nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device,dtype=torch.float32))
        self.lora_B=nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device,dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A,a=math.sqrt(5));self.scale=alpha/rank;self.dropout=nn.Dropout(dropout)
    def forward(self,x):
        y=self.base(x)
        delta=F.linear(F.linear(self.dropout(x).float(),self.lora_A),self.lora_B)*self.scale
        return y+delta.to(y.dtype)


class ValueHead(nn.Module):
    def __init__(self,width,numeric_width,hidden=64):
        super().__init__();self.norm=nn.LayerNorm(width);self.linear1=nn.Linear(width+numeric_width,hidden)
        self.dropout=nn.Dropout(.1);self.linear2=nn.Linear(hidden,18)
        nn.init.zeros_(self.linear2.weight);nn.init.zeros_(self.linear2.bias)
    def forward(self,hidden,numeric):
        x=torch.cat([self.norm(hidden.float()),numeric.float()],dim=-1)
        return self.linear2(self.dropout(F.silu(self.linear1(x)))).reshape(-1,6,3)


def export_head(head):
    a=lambda p:p.detach().float().cpu().numpy().tolist()
    return {'norm_eps':head.norm.eps,'norm_weight':a(head.norm.weight),'norm_bias':a(head.norm.bias),
        'linear1_weight':a(head.linear1.weight),'linear1_bias':a(head.linear1.bias),
        'linear2_weight':a(head.linear2.weight),'linear2_bias':a(head.linear2.bias)}


def combine(raw):
    ref=ACTION_IDS.index(REFERENCE);combined=raw+raw[:,ref:ref+1,:]
    combined=combined.clone();combined[:,ref,:]=raw[:,ref,:]
    return combined[:,:,0],F.softplus(combined[:,:,1:])


def loss_function(raw,target,mask,price=.1):
    logits,cost=combine(raw);weights=mask.float();denominator=weights.sum().clamp_min(1)
    probability=(F.binary_cross_entropy_with_logits(logits,target[:,:,0],reduction='none')*weights).sum()/denominator
    regression=(F.smooth_l1_loss(cost,target[:,:,1:],reduction='none').mean(dim=-1)*weights).sum()/denominator
    truth=target[:,:,0]-price*target[:,:,1];estimated=logits.sigmoid()-price*cost[:,:,0]
    difference=truth[:,:,None]-truth[:,None,:];predicted=estimated[:,:,None]-estimated[:,None,:]
    eligible=mask[:,:,None]&mask[:,None,:];pair_weight=difference.abs()*eligible
    ranking=(F.softplus(-difference.sign()*predicted/.1)*pair_weight).sum()/pair_weight.sum().clamp_min(1)
    return probability+.1*regression+.1*ranking,{'probability_loss':float(probability.detach()),
        'cost_loss':float(regression.detach()),'ranking_loss':float(ranking.detach())}


def cpu_self_test():
    torch.manual_seed(42);torch.set_num_threads(1)
    base=nn.Linear(5,4,bias=False);original=base.weight.detach().clone();layer=LoRALinear(base,2,4.,0.)
    x=torch.randn(32,5);target=base(x).detach()+x[:,:1]*torch.tensor([[1.,-.5,.3,.7]])
    require(torch.equal(layer(x),base(x)),'Zero-initialized adapter changed base outputs')
    optimizer=torch.optim.AdamW([layer.lora_A,layer.lora_B],lr=.05,weight_decay=0.)
    initial=float(F.mse_loss(layer(x),target).detach())
    for _ in range(100):
        optimizer.zero_grad();loss=F.mse_loss(layer(x),target);loss.backward();optimizer.step()
    final=float(F.mse_loss(layer(x),target).detach());require(final<initial/20,'Adapter failed to learn toy residual')
    require(torch.equal(original,base.weight) and base.weight.grad is None,'Frozen base was updated')
    head=ValueHead(4,3).eval()
    with torch.no_grad():head.linear2.weight.normal_(std=.1)
    h=torch.randn(4);n=torch.randn(3)
    with torch.inference_mode():raw=head(h[None],n[None])[0].numpy()
    reproduced=values.dense_head(export_head(head),h.numpy(),n.numpy())
    require(np.max(abs(raw-reproduced))<1e-6,'CPU independent head reproduction failed')
    logits,cost=combine(torch.tensor(raw)[None]);decoded=values.decode(raw)
    for i,a in enumerate(ACTION_IDS):require(abs(decoded[a]['probability']-float(logits[0,i].sigmoid()))<1e-6,'Value decomposition changed')
    target_tensor=torch.zeros((2,6,3));target_tensor[:,:,0]=.5;target_tensor[:,:,1:]=1.
    mask=torch.ones((2,6),dtype=torch.bool);loss,_=loss_function(torch.zeros((2,6,3),requires_grad=True),target_tensor,mask)
    require(torch.isfinite(loss),'Nonfinite masked multitask loss');loss.backward()
    states=[State('a','12 pens.',(1,2),(3,4),'12 + 1 = 13.','length',5632,42,0.,0.),
        State('b','14 pens.',(1,),(3,),'14 + 1 = 15.','length',5632,42,0.,0.)]
    inputs=batch_inputs([{'state':s.to_dict()} for s in states],[0,1],np.zeros(18),np.ones(18),'cpu')
    require(inputs[0].tolist()==[[1,2,3,4],[1,3,151645,151645]] and
        inputs[1].tolist()==[[1,1,1,1],[1,1,0,0]] and inputs[2].shape==(2,18),'Exact-prefix batch inputs changed')
    # Actual pinned architecture, randomly initialized at tiny width: exercises
    # all56 injection sites without downloading language-model weights or CUDA.
    from transformers import Qwen3Config,Qwen3Model
    config=Qwen3Config(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=28,
        num_attention_heads=2,num_key_value_heads=1,head_dim=8,max_position_embeddings=64)
    tiny=Controller(Qwen3Model(config)).cpu();tiny.train()
    frozen={n:p.detach().clone() for n,p in tiny.base.named_parameters() if '.lora_' not in n}
    trainable=[p for p in tiny.parameters() if p.requires_grad];optimizer=torch.optim.AdamW(trainable,lr=.01)
    ids=torch.randint(0,32,(2,8));attention=torch.ones_like(ids);numeric=torch.zeros(2,18)
    target=torch.ones(2,6,3);target[:,:,0]=.8;target[:,0,0]=.2
    for _ in range(4):
        optimizer.zero_grad();prediction,_=tiny(ids,attention,numeric)
        tiny_loss,_=loss_function(prediction,target,torch.ones(2,6,dtype=torch.bool));tiny_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True);optimizer.step()
    require(all(torch.equal(p,frozen[n]) and p.grad is None for n,p in tiny.base.named_parameters() if n in frozen),
        'Tiny Qwen frozen weights changed')
    require(any(bool(p.abs().max()>0) for n,p in tiny.base.named_parameters() if '.lora_B' in n),
        'Adapter gradients did not traverse the Qwen architecture')
    import tempfile
    from safetensors.torch import save_file
    from scripts.audit_lora_study import tensors as read_numpy_tensors
    with tempfile.TemporaryDirectory() as folder:
        path=Path(folder)/'tiny-adapter.safetensors'
        expected={n:p.detach().float().cpu().contiguous() for n,p in tiny.named_parameters() if p.requires_grad}
        save_file(expected,str(path));restored=read_numpy_tensors(path)
        require(set(restored)==set(expected) and all(np.array_equal(v,expected[n].numpy()) for n,v in restored.items()),
            'Independent NumPy adapter-weight reading failed')
    return {'status':'passed','device':'cpu','base_weights_unchanged':True,'toy_initial_loss':initial,'toy_final_loss':final,
        'head_maximum_numeric_difference':float(np.max(abs(raw-reproduced))),'pretrained_language_model_weights_loaded':False,'gpu_allocated_by_test':False,
        'exact_prefix_padding_passed':True,'tiny_random_qwen_cpu_integration_passed':True,
        'independent_adapter_serialization_check_passed':True,
        'tiny_qwen_adapter_modules':len(tiny.adapter_modules),'torch_version':torch.__version__}


class Controller(nn.Module):
    def __init__(self,base,rank=8,alpha=16.,dropout=.05,numeric_width=18):
        super().__init__();self.base=base;self.base.requires_grad_(False);self.adapter_modules=[]
        for name,module in list(base.named_modules()):
            if name.endswith(('.q_proj','.v_proj')) and isinstance(module,nn.Linear):
                parent,attribute=name.rsplit('.',1);setattr(base.get_submodule(parent),attribute,LoRALinear(module,rank,alpha,dropout));self.adapter_modules.append(name)
        require(len(self.adapter_modules)==56,'Unexpected pinned Qwen3 adapter locations')
        self.head=ValueHead(base.config.hidden_size,numeric_width).to(device=next(base.parameters()).device,dtype=torch.float32)
    def forward(self,input_ids,attention_mask,numeric):
        hidden=self.base(input_ids=input_ids,attention_mask=attention_mask,use_cache=False).last_hidden_state
        lengths=attention_mask.sum(dim=1)-1;h=hidden[torch.arange(len(hidden),device=hidden.device),lengths]
        return self.head(h,numeric),h


def load_base(device='cuda'):
    from transformers import AutoModel
    require(device=='cuda' and torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'Need one BF16-capable allocated GPU')
    return AutoModel.from_pretrained(MODEL,revision=REVISION,torch_dtype=torch.bfloat16,local_files_only=True,
        trust_remote_code=False,attn_implementation='sdpa').to(device)


def batch_inputs(items,ids,mean,scale,device):
    states=[State.from_dict(items[i]['state']) for i in ids];tokens=[list(s.prompt+s.reasoning) for s in states]
    require(all(0<len(t)<=8192 for t in tokens),'Do not truncate exact causal prefixes')
    width=max(map(len,tokens));input_ids=torch.full((len(ids),width),151645,dtype=torch.long,device=device)
    attention=torch.zeros_like(input_ids)
    for i,t in enumerate(tokens):input_ids[i,:len(t)]=torch.tensor(t,device=device);attention[i,:len(t)]=1
    numeric=np.array([np.clip((values.numeric(s)-mean)/scale,-6,6) for s in states],np.float32)
    return input_ids,attention,torch.tensor(numeric,device=device)


def initialize_bias(net,y,mask):
    with torch.no_grad():
        means=np.array([y[mask[:,i],i].mean(axis=0) for i in range(6)])
        logits=np.log(np.clip(means[:,0],.01,.99)/(1-np.clip(means[:,0],.01,.99)))
        costs=np.log(np.expm1(np.clip(means[:,1:],.01,20)))
        raw=np.c_[logits,costs];reference=raw[values.REF].copy();raw-=reference;raw[values.REF]=reference
        net.head.linear2.bias.copy_(torch.tensor(raw.reshape(-1),device=net.head.linear2.bias.device,dtype=torch.float32))


def train_one(items,ids,output,*,epochs=4,seed=42,batch_size=8,deadline=None,loss_fn=None,prices=(0.,.05,.1,.2)):
    output=Path(output);output.mkdir(parents=True,exist_ok=False);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    torch.cuda.manual_seed_all(seed);base=load_base();net=Controller(base)
    y,mask=values.targets(items);numeric=np.array([values.numeric(State.from_dict(items[i]['state'])) for i in ids])
    mean=numeric.mean(axis=0);scale=np.where(numeric.std(axis=0)<1e-6,1.,numeric.std(axis=0));initialize_bias(net,y[ids],mask[ids])
    parameters=[(n,p) for n,p in net.named_parameters() if p.requires_grad]
    require(all('.lora_' in n or n.startswith('head.') for n,p in parameters),'Optimizer contains frozen base weights')
    optimizer=torch.optim.AdamW([{'params':[p for n,p in parameters if '.lora_' in n],'lr':1e-4},
        {'params':[p for n,p in parameters if n.startswith('head.')],'lr':5e-4}],weight_decay=.01)
    history=[];started=time.perf_counter();rng=np.random.default_rng(seed);device='cuda'
    for epoch in range(epochs):
        net.train();order=np.array(ids)[rng.permutation(len(ids))];losses=[]
        for offset in range(0,len(order),batch_size):
            require(deadline is None or time.time()<deadline,'Protected training deadline reached')
            selected=order[offset:offset+batch_size].tolist();inputs=batch_inputs(items,selected,mean,scale,device)
            raw,_=net(*inputs);target=torch.tensor(y[selected],device=device);eligible=torch.tensor(mask[selected],device=device)
            loss,parts=(loss_fn or loss_function)(raw,target,eligible,float(rng.choice(prices)))
            require(bool(torch.isfinite(loss)),'Nonfinite controller training loss');optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_([p for n,p in parameters],1.,error_if_nonfinite=True);optimizer.step();losses.append(float(loss.detach()))
        row={'epoch':epoch+1,'loss':float(np.mean(losses)),'minibatch_steps':len(losses),'elapsed_seconds':time.perf_counter()-started};history.append(row);print(json.dumps(row),flush=True)
    net.eval();torch.cuda.synchronize()
    frozen_parameters=[p for n,p in net.base.named_parameters() if '.lora_' not in n]
    require(all(not p.requires_grad and p.grad is None for p in frozen_parameters),'Frozen base received gradients')
    from safetensors.torch import save_file
    tensors={n:p.detach().float().cpu().contiguous() for n,p in parameters};save_file(tensors,str(output/'adapter_and_head.safetensors'))
    record={'schema':'lora_action_values_v1','model_id':MODEL,'revision':REVISION,'rank':8,'alpha':16.,'target_modules':['q_proj','v_proj'],
        'controller_dtype':'bfloat16','acting_reasoner_modified':False,'trainable_parameters':sum(p.numel() for n,p in parameters),
        'frozen_base_gradients_absent':True,'optimizer_parameter_names':[n for n,p in parameters],
        'adapter_modules':net.adapter_modules,'numeric_mean':mean.tolist(),'numeric_scale':scale.tolist(),'value_head':export_head(net.head),
        'regression':'lora_action_values','training_questions':[items[i]['question_key'] for i in ids],
        'epochs':epochs,'seed':seed,'history':history,'adapter_and_head_sha256':digest(output/'adapter_and_head.safetensors'),
        'source_sha256':digest(__file__),'math_source_sha256':digest('scripts/lora_value_math.py'),'action_ids':list(ACTION_IDS),
        'training_loss':'Masked soft-label BCE +0.1 cost Huber +0.1 paired utility ranking; prices0/.05/.1/.2, tokens/1024.',
        'wall_seconds':time.perf_counter()-started}
    if loss_fn is not None:record['training_loss']=loss_fn.__doc__.strip()
    (output/'controller.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n');return net,record


def predict_items(net,record,items,ids,batch_size=8):
    net.eval();out={};vectors=[]
    for start in range(0,len(ids),batch_size):
        selected=ids[start:start+batch_size];inputs=batch_inputs(items,selected,np.array(record['numeric_mean']),np.array(record['numeric_scale']),'cuda')
        with torch.inference_mode():raw,hidden=net(*inputs)
        raw=raw.float().cpu().numpy();hidden=hidden.float().cpu().numpy();vectors.extend(hidden)
        for i,r in zip(selected,raw):out[items[i]['state']['problem_id']]=values.decode(r)
    return out,np.array(vectors,np.float32)


def load_trained(path):
    path=Path(path);record=json.loads((path/'controller.json').read_text())
    require(digest(path/'adapter_and_head.safetensors')==record['adapter_and_head_sha256'],'Controller weights changed')
    base=load_base();net=Controller(base,record['rank'],record['alpha'])
    from safetensors.torch import load_file
    state=load_file(str(path/'adapter_and_head.safetensors'),device='cuda');expected={n for n,p in net.named_parameters() if p.requires_grad}
    require(set(state)==expected,'Missing or unexpected trainable controller parameters')
    net.load_state_dict(state,strict=False);net.requires_grad_(False);net.eval();return net,record


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--self-test-cpu',action='store_true')
    args=parser.parse_args();require(args.self_test_cpu,'Use the protected study driver for GPU training')
    print(json.dumps(cpu_self_test()))
