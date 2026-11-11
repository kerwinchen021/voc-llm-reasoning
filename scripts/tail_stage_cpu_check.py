"""CPU-only gain-loss and padded feature integration; no pretrained weights."""
import json
from types import SimpleNamespace
import numpy as np
import torch
from scripts.audit_compare_study import require
from scripts.lora_value_controller import combine
from scripts.lora_value_math import REF
from scripts.measure_tail_stage import exact_hidden_batch
from scripts.train_tail_stage import paired_loss
from voc_controller.state import State


def run():
    torch.manual_seed(1); torch.set_num_threads(1)
    raw = torch.zeros((4, 6, 3), requires_grad=True)
    target = torch.ones_like(raw); target[:, :, 0] = torch.tensor([.2, .6, .8, .9, .85, .55])
    mask = torch.ones((4, 6), dtype=torch.bool); mask[:, 4] = False
    def error():
        p = combine(raw)[0].sigmoid()
        gain = p-p[:, REF:REF+1]; truth = target[:, :, 0]-target[:, REF:REF+1, 0]
        return float(((gain-truth).square()*mask).sum().detach()/mask.sum())
    initial = error(); optimizer = torch.optim.Adam([raw], lr=.05)
    for _ in range(200):
        optimizer.zero_grad(); loss, _ = paired_loss(raw, target, mask); loss.backward(); optimizer.step()
    final = error(); require(final < initial/20, 'Direct paired-gain loss did not learn counterfactual differences')
    class FakeBase(torch.nn.Module):
        def forward(self, input_ids, attention_mask, use_cache):
            require(use_cache is False, 'Unexpected feature cache')
            # Position-sensitive features expose incorrect right-padding gathers.
            h = input_ids.float()+torch.arange(input_ids.shape[1], device=input_ids.device)[None, :]
            return SimpleNamespace(last_hidden_state=h[:, :, None].expand(-1, -1, 1024))
    net = SimpleNamespace(base=FakeBase())
    states = [State('a', 'a', (1, 2), (3,), 'x', 'length', 5632, 42, 0., 0.),
        State('b', 'b', (7,), (8,), 'y', 'length', 5632, 42, 0., 0.)]
    batched = exact_hidden_batch(net, states, 'cpu')
    serial = np.r_[exact_hidden_batch(net, states[:1], 'cpu'), exact_hidden_batch(net, states[1:], 'cpu')]
    require(np.array_equal(batched, serial) and batched[:, 0].tolist() == [5., 9.], 'Padded exact-prefix extraction differs')
    return {'status': 'passed', 'device': 'cpu', 'pretrained_weights_loaded': False,
        'gpu_allocated': False, 'initial_paired_gain_mse': initial, 'final_paired_gain_mse': final,
        'batched_serial_feature_parity': True, 'masked_ineligible_actions': True}


if __name__ == '__main__': print(json.dumps(run()))
