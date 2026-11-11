"""Fresh measured features from either the frozen v2 or trained LoRA encoder."""
from __future__ import annotations
import time
import numpy as np
from scripts.audit_compare_study import require
from scripts.semantic_features import FrozenFeatures, prefix_hash


class ControllerFeatures:
    def __init__(self, model_path):
        import torch
        from scripts.lora_value_controller import load_trained
        self.torch = torch; self.frozen = FrozenFeatures(); self.learned, self.record = load_trained(model_path)
        self.metadata = {'frozen': self.frozen.metadata, 'learned': {
            'model_id': self.record['model_id'], 'revision': self.record['revision'], 'dtype': 'bfloat16',
            'width': 1024, 'rank': 8, 'adapter_and_head_sha256': self.record['adapter_and_head_sha256'],
            'parameters_frozen_at_evaluation': True, 'acting_reasoner_modified': False,
            'feature_cache_used_at_evaluation': False}}

    def extract(self, states, kind):
        if kind == 'joint_v2': return self.frozen.extract(states)
        require(kind == 'lora', 'Unknown exact feature encoder')
        torch = self.torch; torch.cuda.synchronize(); started = time.perf_counter(); vectors = []
        for state in states:
            prefix = list(state.prompt+state.reasoning); require(0 < len(prefix) <= 8192, 'Never truncate the causal prefix')
            ids = torch.tensor([prefix], dtype=torch.long, device='cuda')
            with torch.inference_mode():
                output = self.learned.base(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
                vector = output.last_hidden_state[0, -1].float().cpu().numpy().copy()
            require(np.isfinite(vector).all(), 'Nonfinite learned feature'); vectors.append(vector)
            del ids, output
        torch.cuda.synchronize()
        return np.array(vectors, np.float32), {'wall_seconds': time.perf_counter()-started, 'gpu_forward_calls': len(states),
            'prefix_sha256': [prefix_hash(s) for s in states], 'source': 'fresh separate BF16 LoRA encoder, no truncation or cache'}
