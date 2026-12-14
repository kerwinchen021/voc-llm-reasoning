from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import threading
import time
import unittest

from scripts.continuous_backend import ContinuousBackend


class Engine:
    def __init__(self,corrupt=False,fail=False):
        self.requests={};self.finished=[];self.corrupt=corrupt;self.fail=fail
    def get_num_unfinished_requests(self):return len(self.requests)
    def add_request(self,key,prompt,params):
        self.requests[key]=[prompt['prompt_token_ids'],params.max_tokens,0,time.perf_counter()]
    def step(self):
        if self.fail:raise RuntimeError('intentional engine failure')
        time.sleep(.002);outputs=[]
        for key,item in list(self.requests.items()):
            prefix,budget,steps,start=item;item[2]+=1
            if item[2]>=budget:
                self.finished.append(prefix[0]);del self.requests[key]
                outputs.append(SimpleNamespace(request_id=key,finished=True,
                    prompt_token_ids=[999] if self.corrupt else prefix,
                    outputs=[SimpleNamespace(token_ids=[1]*budget,finish_reason='length')],
                    metrics=SimpleNamespace(arrival_time=start,finished_time=time.perf_counter())))
        return outputs


def backend(engine):
    return SimpleNamespace(engine=SimpleNamespace(llm_engine=engine),context_limit=8192,
        sampling=SimpleNamespace(temperature=.6,top_p=.95,top_k=20),params_cls=lambda **kw:SimpleNamespace(**kw),
        eos_ids=[2],think_end=3,tokenizer=SimpleNamespace(decode=lambda ids,**kw:str(ids)))


class ContinuousBackendTests(unittest.TestCase):
    def test_finished_request_can_start_next_phase_before_slow_peer(self):
        engine=Engine()
        with ContinuousBackend(backend(engine),final_only='fixture-final-only',window_seconds=.001) as service:
            with ThreadPoolExecutor(2) as pool:
                slow=pool.submit(service.generate,[10],40,42,reasoning=True)
                def fast_pipeline():
                    service.generate([20],1,42,reasoning=True)
                    return service.generate([30],1,43,reasoning=False)
                fast=pool.submit(fast_pipeline)
                fast.result(timeout=2)
                self.assertFalse(slow.done(),'Whole-wave barrier would delay the fast follow-up')
                slow.result(timeout=2)
        self.assertLess(engine.finished.index(30),engine.finished.index(10))

    def test_engine_failure_reaches_all_pending_futures_without_deadlock(self):
        service=ContinuousBackend(backend(Engine(fail=True)),final_only='fixture',window_seconds=.02)
        with self.assertRaisesRegex(RuntimeError,'intentional'):
            with service:
                with ThreadPoolExecutor(3) as pool:
                    jobs=[pool.submit(service.generate,[i+1],5,42,reasoning=True) for i in range(3)]
                    for job in jobs:
                        with self.assertRaisesRegex(RuntimeError,'intentional'):job.result(timeout=2)

    def test_prefix_changes_are_rejected_and_seed_sampling_preserved(self):
        with self.assertRaisesRegex(ValueError,'exact input'):
            with ContinuousBackend(backend(Engine(corrupt=True)),final_only='fixture') as service:
                service.generate([10],1,77,reasoning=True)
        engine=Engine();base=backend(engine);record=[]
        base.params_cls=lambda **kw:(record.append(kw) or SimpleNamespace(**kw))
        with ContinuousBackend(base,final_only='fixture') as service:
            result=service.generate([11],2,77,reasoning=False)
        self.assertEqual(result.token_ids,[1,1]);self.assertEqual(record[0]['seed'],77)
        self.assertEqual(record[0]['stop_token_ids'],[2]);self.assertEqual(record[0]['max_tokens'],2)


if __name__=='__main__':unittest.main()
