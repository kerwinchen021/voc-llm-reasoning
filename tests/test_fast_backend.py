from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import unittest

from voc_baseline.config import SamplingConfig
from voc_baseline.inference import FixtureBackend, Generation
from voc_baseline.vllm_backend import VLLMBackend
from voc_controller.batching import BatchingBackend


class FastBackendTests(unittest.TestCase):
    def test_exact_prefix_seed_stop_and_budget_contract(self):
        backend = VLLMBackend.__new__(VLLMBackend)
        backend.context_limit, backend.eos_ids, backend.think_end = 100, [99], 98
        backend.sampling = SamplingConfig()
        backend.params_cls = lambda **kw: kw
        backend.tokenizer = SimpleNamespace(decode=lambda ids, **kw: str(ids))
        calls = []
        def generate(prompts, parameters, **kwargs):
            calls.extend(parameters)
            return [SimpleNamespace(prompt_token_ids=p['prompt_token_ids'], metrics=None,
                     outputs=[SimpleNamespace(token_ids=[5, 98 if i == 0 else 99], finish_reason='stop')])
                    for i, p in enumerate(prompts)]
        backend.engine = SimpleNamespace(generate=generate)
        result = backend.generate_many([([1, 2], 3, 41, True), ([3, 4], 4, 42, False)])
        self.assertEqual([g.finish_reason for g in result], ['think_end', 'eos'])
        self.assertEqual([p['seed'] for p in calls], [41, 42])
        self.assertEqual(calls[0]['stop_token_ids'], [99, 98])
        self.assertEqual(result[0].token_ids, [5, 98])
        backend.engine.generate = lambda *args, **kw: [SimpleNamespace(prompt_token_ids=[1], metrics=None,
            outputs=[SimpleNamespace(token_ids=[5], finish_reason='stop')])]
        with self.assertRaisesRegex(ValueError, 'stop token'):
            backend.generate([1], 3, 42, reasoning=False)
        with self.assertRaisesRegex(ValueError, 'context'):
            backend.generate([1]*99, 3, 42, reasoning=False)

    def test_batch_requests_are_not_lost_or_reassigned(self):
        class Many(FixtureBackend):
            def generate_many(self, requests):
                return [Generation([seed], str(prefix), 'length', 0.) for prefix, budget, seed, reasoning in requests]
        with BatchingBackend(Many()) as batch, ThreadPoolExecutor(max_workers=12) as pool:
            futures = [pool.submit(batch.generate, [i], 4, i+100, reasoning=True) for i in range(24)]
            outputs = [f.result() for f in futures]
        self.assertEqual([g.token_ids for g in outputs], [[i+100] for i in range(24)])
        self.assertEqual([g.text for g in outputs], [str([i]) for i in range(24)])
        self.assertEqual(sum(batch.batch_sizes), 24)

    def test_batch_failure_reaches_every_waiting_caller(self):
        class Broken:
            def generate_many(self, requests):
                raise RuntimeError('Engine failure')
        with BatchingBackend(Broken()) as batch, ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(batch.generate, [i], 4, i, reasoning=True) for i in range(4)]
            for future in futures:
                with self.assertRaisesRegex(RuntimeError, 'Engine failure'):
                    future.result(timeout=5)


if __name__ == '__main__':
    unittest.main()
