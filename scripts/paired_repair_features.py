"""One frozen BF16 backbone, with cached adapters for new/previous control."""
from pathlib import Path
import json,time
from scripts.audit_compare_study import digest,require
from scripts.dense_stop_design import ENCODER
from scripts.paired_repair_lora import load
from scripts.semantic_features import prefix_hash


def switch_adapter(parameters,weights):
    import torch
    require(bool(weights) and all('.lora_' in name and name in parameters for name in weights),'Adapter switch attempted non-adapter mutation')
    with torch.no_grad():
        for name,value in weights.items():parameters[name].copy_(value)


class RepairFeatures:
    def __init__(self,path):
        import torch
        from safetensors.torch import load_file
        path=Path(path);self.net,record=load(path);self.parameters=dict(self.net.named_parameters())
        prior=json.loads((ENCODER/'controller.json').read_text())
        require(record['model_id']==prior['model_id'] and record['revision']==prior['revision']
            and record['rank']==prior['rank'] and record['alpha']==prior['alpha'],'Shared encoder geometry differs')
        self.cached={};self.metadata={}
        for key,folder,r in [('repair',path,record),('previous',ENCODER,prior)]:
            weights=folder/'adapter_and_head.safetensors';require(digest(weights)==r['adapter_and_head_sha256'],'Encoder cache checksum differs')
            state=load_file(str(weights),device='cuda');self.cached[key]={n:v for n,v in state.items() if '.lora_' in n}
            require(set(self.cached[key])=={n for n in self.parameters if '.lora_' in n},'Missing cached adapter')
            self.metadata[key]={k:r[k] for k in ('model_id','revision','adapter_and_head_sha256')}
        self.current='repair'

    def extract(self,states,family=None):
        import torch
        from scripts.measure_tail_stage import exact_hidden_batch
        key='previous' if family=='previous' else 'repair';torch.cuda.synchronize();start=time.perf_counter();switched=key!=self.current
        if switched:
            switch_adapter(self.parameters,self.cached[key])
            self.current=key
        hidden=exact_hidden_batch(self.net,states);torch.cuda.synchronize()
        return hidden,dict(wall_seconds=time.perf_counter()-start,gpu_forward_calls=1,gpu_sequences=len(states),
            prefix_sha256=[prefix_hash(s) for s in states],controller_encoder=key,adapter_switched=switched,
            shared_frozen_backbone=True,adapter_and_head_sha256=self.metadata[key]['adapter_and_head_sha256'],
            source='One exact-prefix batched BF16 encoder forward. Cached-adapter switching, when needed, is included in measured feature time.')
