"""Measured frozen-solver last-token features; no generation or gold inputs."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import time
import numpy as np

MODEL='Qwen/Qwen3-0.6B'
REVISION='c1899de289a04d12100db370d81485cdf75e47ca'


def prefix_hash(state):
    return hashlib.sha256(json.dumps(list(state.prompt+state.reasoning),separators=(',',':')).encode()).hexdigest()


class FrozenFeatures:
    def __init__(self):
        import torch
        from transformers import AutoModel
        if not torch.cuda.is_available():raise ValueError('Real semantic features require CUDA')
        self.torch=torch
        self.model=AutoModel.from_pretrained(MODEL,revision=REVISION,torch_dtype=torch.float16,
            local_files_only=True,trust_remote_code=False,attn_implementation='sdpa').to('cuda').eval()
        self.model.requires_grad_(False)
        self.metadata={'model_id':MODEL,'revision':REVISION,'dtype':'float16','device':'cuda',
            'pooling':'last exact prompt+reasoning token, no truncation, one state per forward',
            'width':self.model.config.hidden_size,'frozen_parameters':True,'feature_cache_used_at_evaluation':False,
            'versions':{p:importlib.metadata.version(p) for p in ('torch','transformers')}}

    def extract(self,states):
        torch=self.torch;torch.cuda.synchronize();started=time.perf_counter();vectors=[]
        # Small forwards keep the second model within the T4 memory reserve.
        for state in states:
            prefix=list(state.prompt+state.reasoning)
            if not prefix or len(prefix)>8192:raise ValueError('Invalid feature prefix')
            ids=torch.tensor([prefix],dtype=torch.long,device='cuda')
            with torch.inference_mode():
                output=self.model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False)
                vector=output.last_hidden_state[0,-1].float().cpu().numpy().copy()
            if not np.isfinite(vector).all():raise ValueError('Nonfinite frozen state feature')
            vectors.append(vector)
            del output,ids
        torch.cuda.synchronize()
        return np.asarray(vectors,dtype=np.float32),{'wall_seconds':time.perf_counter()-started,
            'gpu_forward_calls':len(states),'prefix_sha256':[prefix_hash(s) for s in states],
            'source':'fresh frozen-model forwards in this measured service call'}
