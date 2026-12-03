"""Tiny stand-ins for the Hugging Face tokenizer and model, so the v68 runner can be tested without downloads.

Token ids: 1 = eos, 2 = <|im_end|>, 3 = </think>; any character c is ord(c) + 10. The fake model is scripted: each
forward call makes the next token in `queue` the argmax, and generate() returns `think` as the sampled thinking.

The fake KV cache behaves like transformers' DynamicCache: a forward call without a cache starts a new one, a call
with a cache appends to it (and returns the same object). Tests read `cache.length` to check what the model has seen.
"""

import json
from types import SimpleNamespace

import numpy as np
import torch

EOS, IM_END, THINK_END = 1, 2, 3
VOCAB = 256
HIDDEN = 4
LAYERS = (1, 2)
PCA_DIM = 2
N_FEATURES = len(LAYERS) * PCA_DIM + 6
POS = len(LAYERS) * PCA_DIM          # index of the position feature t/512


def tid(text):
    return [ord(c) + 10 for c in text]


class FakeTokenizer:
    def __init__(self, im_end=True, template="dict"):
        self.eos_token_id = EOS
        self.im_end = im_end
        self.template = template

    def get_vocab(self):
        return {"<|im_end|>": IM_END} if self.im_end else {}

    def convert_tokens_to_ids(self, token):
        return {"<|im_end|>": IM_END, "</think>": THINK_END}[token]

    def encode(self, text, add_special_tokens=False):
        return tid(text)

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i - 10) for i in ids if i >= 10)

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        ids = tid("U:") + tid(messages[0]["content"][-3:])
        if self.template == "dict":
            return {"input_ids": ids, "attention_mask": [1] * len(ids)}
        if self.template == "nested":
            return [ids]
        return ids


class FakeCache:
    def __init__(self):
        self.length = 0


class FakeModel:
    def __init__(self, think=(), queue=()):
        self.think = list(think)
        self.queue = list(queue)
        self.calls = []
        self.generate_calls = []
        self.caches = []

    def to(self, device):
        return self

    def eval(self):
        return self

    def generate(self, input_ids, **kwargs):
        self.generate_calls.append(dict(kwargs, seed=torch.initial_seed(), prompt=input_ids[0].tolist()))
        return torch.cat([input_ids, torch.tensor([self.think], dtype=input_ids.dtype).reshape(1, -1)], dim=1)

    def __call__(self, input_ids, use_cache=True, output_hidden_states=False, past_key_values=None):
        if past_key_values is None:
            past_key_values = FakeCache()
            self.caches.append(past_key_values)
        elif not isinstance(past_key_values, FakeCache):
            raise TypeError("past_key_values must be the cache returned by a previous call")
        past_key_values.length += input_ids.shape[1]
        self.calls.append(dict(tokens=input_ids[0].tolist(), hidden=output_hidden_states, cache=past_key_values.length))
        nxt = self.queue.pop(0) if self.queue else EOS
        logits = torch.zeros(1, input_ids.shape[1], VOCAB)
        logits[0, -1, nxt] = 5.0
        hidden = None
        if output_hidden_states:
            hidden = tuple(torch.full((1, input_ids.shape[1], HIDDEN), float(k)) for k in range(max(LAYERS) + 1))
        return SimpleNamespace(logits=logits, hidden_states=hidden, past_key_values=past_key_values)


def write_weights(folder, stop_bias=-1.0, with_layers=True, stop_after=None):
    """Fake deployment weights. stop_bias > 0 makes every mode STOP at the first token; < 0 never stops.
    stop_after=k makes the policy STOP when the position feature passes k (i.e. at answer token t = k + 1)."""
    meta = {"revision": "fake-rev", "layers": list(LAYERS), "pca_dim": PCA_DIM, "think_tokens": 4,
            "exit_max_tokens": 5}
    (folder / "voc_v68_controller.json").write_text(json.dumps(meta))
    theta = np.zeros(N_FEATURES + 2)
    theta[-1] = stop_bias
    if stop_after is not None:
        theta[POS] = 512.0
        theta[-1] = -(stop_after + 0.5)
    np.savez(folder / "voc_v68_controller.npz", scaler_mean=np.zeros(N_FEATURES), scaler_scale=np.ones(N_FEATURES),
             stop_coef=np.full(N_FEATURES, 0.1), stop_intercept=np.array([0.0]),
             pg_theta_accuracy_first=theta, pg_theta_balanced=theta, pg_theta_token_first=theta)
    pca = {"mu": [torch.zeros(HIDDEN) for _ in LAYERS], "V": [torch.ones(HIDDEN, PCA_DIM + 1) for _ in LAYERS]}
    if with_layers:
        pca["layers"] = list(LAYERS)
    torch.save(pca, folder / "pca.pt")
    return meta
