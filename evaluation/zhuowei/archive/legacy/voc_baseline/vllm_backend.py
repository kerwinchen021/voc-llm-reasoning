"""Optional exact-token vLLM adapter, isolated from the existing HF environment."""
from __future__ import annotations

import hashlib
import importlib.metadata
import time

from .inference import Generation, HFBackend


class VLLMBackend(HFBackend):
    def __init__(self, config, sampling):
        import torch
        from transformers import AutoConfig, AutoTokenizer, GenerationConfig
        from huggingface_hub import snapshot_download
        from vllm import LLM, SamplingParams
        if not torch.cuda.is_available() or config.dtype != 'float16':
            raise ValueError('This study requires CUDA and explicit float16')
        options = {'revision': config.revision, 'local_files_only': config.local_files_only,
                   'trust_remote_code': False}
        model_config = AutoConfig.from_pretrained(config.id, **options)
        if model_config.model_type != 'qwen3':
            raise ValueError('Only dense Qwen3 is supported')
        self.tokenizer = AutoTokenizer.from_pretrained(config.id, **options)
        generation = GenerationConfig.from_pretrained(config.id, **options)
        eos = generation.eos_token_id or self.tokenizer.eos_token_id
        self.eos_ids = [eos] if isinstance(eos, int) else list(eos)
        self.think_end = self.encode('</think>')[0]
        if len(self.encode('</think>')) != 1:
            raise ValueError('Missing thinking boundary token')
        self.torch, self.device, self.sampling = torch, 'cuda', sampling
        self.params_cls = SamplingParams
        self.context_limit = min(8192, model_config.max_position_embeddings)
        snapshot = snapshot_download(config.id, revision=config.revision,
                                     local_files_only=config.local_files_only)
        self.engine = LLM(model=snapshot, tokenizer=snapshot, dtype='float16',
                          trust_remote_code=False, tensor_parallel_size=1,
                          max_model_len=self.context_limit, gpu_memory_utilization=.75,
                          enforce_eager=True, enable_prefix_caching=False,
                          max_num_seqs=16, seed=42, generation_config='vllm')
        self.metadata = {'backend': 'vllm', 'model_id': config.id,
                         'requested_revision': config.revision,
                         'resolved_revision': getattr(model_config, '_commit_hash', config.revision),
                         'device': 'cuda', 'dtype': 'float16',
                         'gpu_name': torch.cuda.get_device_name(),
                         'versions': {p: importlib.metadata.version(p) for p in ('vllm', 'torch', 'transformers')},
                         'chat_template_sha256': hashlib.sha256(self.tokenizer.chat_template.encode()).hexdigest(),
                         'context_limit': self.context_limit, 'prefix_caching': False,
                         'enforce_eager': True, 'max_num_seqs': 16}

    def generate_many(self, requests):
        parameters = []
        for request in requests:
            prefix, budget, seed, reasoning = request[:4]
            sampling = request[4] if len(request) == 5 and request[4] is not None else self.sampling
            if len(prefix)+budget > self.context_limit:
                raise ValueError('Generation exceeds the configured context')
            parameters.append(self.params_cls(max_tokens=budget, seed=seed,
                temperature=sampling.temperature, top_p=sampling.top_p, top_k=sampling.top_k,
                stop_token_ids=self.eos_ids+([self.think_end] if reasoning else []),
                skip_special_tokens=False, include_stop_str_in_output=True))
        start = time.perf_counter()
        output = self.engine.generate([{'prompt_token_ids': list(r[0])} for r in requests],
                                      parameters, use_tqdm=False)
        wall = time.perf_counter()-start
        if len(output) != len(requests):
            raise ValueError('Engine returned an incomplete request batch')
        generations = []
        for request, result in zip(requests, output):
            prefix, budget, seed, reasoning = request[:4]
            if list(result.prompt_token_ids) != list(prefix):
                raise ValueError('Engine changed or reordered exact input token prefixes')
            completion = result.outputs[0]
            tokens = list(completion.token_ids)
            if len(tokens) > budget:
                raise ValueError('Engine exceeded token budget')
            if completion.finish_reason == 'stop':
                if not tokens or tokens[-1] not in self.eos_ids+([self.think_end] if reasoning else []):
                    raise ValueError('Engine omitted the generated stop token; exact continuation cannot be guaranteed')
                finish = 'think_end' if reasoning and tokens[-1] == self.think_end else 'eos'
            elif completion.finish_reason == 'length':
                finish = 'length'
            else:
                raise ValueError('Unexpected engine termination')
            metrics = result.metrics
            elapsed = (metrics.finished_time-metrics.arrival_time if metrics is not None and
                       metrics.finished_time is not None else wall)
            generations.append(Generation(tokens, self.tokenizer.decode(tokens, skip_special_tokens=True), finish, elapsed))
        return generations

    def generate(self, prefix, max_tokens, seed, *, reasoning, sampling=None):
        return self.generate_many([(prefix, max_tokens, seed, reasoning, sampling)])[0]
