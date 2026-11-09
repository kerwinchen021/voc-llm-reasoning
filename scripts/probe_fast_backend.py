"""Compatibility probe on a toy question, never a benchmark performance claim."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import time

from voc_baseline.config import ModelConfig, SamplingConfig
from voc_baseline.vllm_backend import VLLMBackend
from voc_controller.batching import BatchingBackend


def main():
    start = time.perf_counter()
    backend = VLLMBackend(ModelConfig(revision='c1899de289a04d12100db370d81485cdf75e47ca',
                                      device='cuda', dtype='float16', local_files_only=True), SamplingConfig())
    loaded = time.perf_counter()
    prefix = backend.prepare('A toy arithmetic check: compute 17 times 23 plus 41. Explain the calculation.')
    reason = backend.generate(prefix, 64, 42, reasoning=True)
    if reason.finish_reason == 'eos':
        raise ValueError('Unexpected EOS inside the probe reasoning phase')
    answer = backend.generate(prefix+reason.token_ids+backend.finalization_suffix(reason), 4096, 43, reasoning=False)
    with BatchingBackend(backend) as batch, ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(batch.generate, prefix, 32, seed, reasoning=True) for seed in range(44, 48)]
        result = [f.result() for f in futures]
    report = {'compatibility_passed': True, 'question_scope': 'Toy arithmetic only; not accuracy evaluation',
              'backend': backend.metadata, 'load_wall_s': loaded-start,
              'probe_wall_s': time.perf_counter()-loaded,
              'generated_tokens': len(reason.token_ids)+len(answer.token_ids)+sum(len(g.token_ids) for g in result),
              'batch_sizes': batch.batch_sizes, 'exact_stop_token_contract': True}
    Path('outputs/gain-study-001').mkdir(parents=True, exist_ok=True)
    Path('outputs/gain-study-001/fast_probe.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
