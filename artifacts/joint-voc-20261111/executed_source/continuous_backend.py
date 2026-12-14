"""Release each completed generation without a whole-wave Python barrier.

The frozen vLLM adapter and its sampling/prefix conventions stay unchanged.
One worker owns the documented v0.11.2 LLMEngine.add_request/step interface.
"""
from __future__ import annotations

from concurrent.futures import Future
from itertools import count
import hashlib
import json
from queue import Empty,Queue
from threading import Lock,Thread
import time
import uuid

from voc_baseline.inference import Generation


class ContinuousBackend:
    def __init__(self,backend,final_only=None,window_seconds=.01):
        self.backend=backend;self.engine=backend.engine.llm_engine
        if final_only is None:
            from vllm.sampling_params import RequestOutputKind
            final_only=RequestOutputKind.FINAL_ONLY
        self.final_only=final_only;self.window=window_seconds
        self.queue=Queue();self.lock=Lock();self.closed=False;self.failure=None
        self.events=[];self.active={};self.counter=count();self.nonce=uuid.uuid4().hex
        self.worker=Thread(target=self._run,daemon=True,name='voc-continuous-engine')

    def __getattr__(self,name):return getattr(self.backend,name)

    def __enter__(self):
        if hasattr(self.engine,'get_num_unfinished_requests'):
            if self.engine.get_num_unfinished_requests():raise ValueError('Engine is not idle')
        self.worker.start();return self

    def __exit__(self,*args):
        with self.lock:self.closed=True;self.queue.put(None)
        self.worker.join()
        if self.failure is not None and not args[0]:raise self.failure

    def generate(self,prefix,budget,seed,*,reasoning,sampling=None):
        future=Future();request=(list(prefix),budget,seed,reasoning,sampling)
        with self.lock:
            if self.failure is not None:raise self.failure
            if self.closed:raise RuntimeError('Continuous engine is closed')
            self.queue.put((request,future,time.perf_counter()))
        return future.result()

    def _submit(self,ticket):
        request,future,enqueued=ticket;prefix,budget,seed,reasoning,sampling=request
        if not prefix or type(budget) is not int or budget<1 or len(prefix)+budget>self.context_limit:
            raise ValueError('Invalid exact-token request or context budget')
        sampling=sampling or self.sampling
        params=self.params_cls(max_tokens=budget,seed=seed,temperature=sampling.temperature,
            top_p=sampling.top_p,top_k=sampling.top_k,
            stop_token_ids=self.eos_ids+([self.think_end] if reasoning else []),
            skip_special_tokens=False,include_stop_str_in_output=True,output_kind=self.final_only)
        key='voc-'+self.nonce+'-'+str(next(self.counter));submitted=time.perf_counter()
        self.active[key]=(ticket,submitted)
        self.engine.add_request(key,{'prompt_token_ids':prefix},params)
        self.events.append({'event':'submitted','request_id':key,'enqueued_s':enqueued,
            'submitted_s':submitted,'budget':budget,'seed':seed,'reasoning':reasoning,
            'prefix_sha256':hashlib.sha256(json.dumps(prefix,separators=(',',':')).encode()).hexdigest(),
            'active_requests':len(self.active)})

    def _complete(self,result):
        if not result.finished:return
        if result.request_id not in self.active:raise ValueError('Unknown or duplicate engine completion')
        (request,future,enqueued),submitted=self.active[result.request_id]
        prefix,budget,seed,reasoning,sampling=request
        if list(result.prompt_token_ids)!=prefix:raise ValueError('Engine changed exact input prefix')
        if len(result.outputs)!=1:raise ValueError('Expected exactly one completion')
        completion=result.outputs[0];tokens=list(completion.token_ids)
        if len(tokens)>budget:raise ValueError('Engine exceeded token budget')
        if completion.finish_reason=='stop':
            if not tokens or tokens[-1] not in self.eos_ids+([self.think_end] if reasoning else []):
                raise ValueError('Engine omitted the generated stop token')
            finish='think_end' if reasoning and tokens[-1]==self.think_end else 'eos'
        elif completion.finish_reason=='length':finish='length'
        else:raise ValueError('Unexpected engine completion reason')
        finished=time.perf_counter();metrics=result.metrics
        elapsed=(metrics.finished_time-metrics.arrival_time if metrics is not None and
                 metrics.finished_time is not None else finished-submitted)
        if elapsed<0:raise ValueError('Negative engine duration')
        generation=Generation(tokens,self.tokenizer.decode(tokens,skip_special_tokens=True),finish,elapsed)
        del self.active[result.request_id]
        self.events.append({'event':'finished','request_id':result.request_id,'finished_s':finished,
            'resolved_s':time.perf_counter(),'token_count':len(tokens),'active_requests':len(self.active)})
        future.set_result(generation)

    def _run(self):
        ticket=None
        try:
            closing=False
            while True:
                tickets=[]
                if not self.active:
                    if closing:return
                    ticket=self.queue.get()
                    if ticket is None:return
                    tickets.append(ticket);deadline=time.monotonic()+self.window
                    while len(tickets)<16:
                        try:ticket=self.queue.get(timeout=max(.0001,deadline-time.monotonic()))
                        except Empty:break
                        if ticket is None:closing=True;break
                        tickets.append(ticket)
                        if time.monotonic()>=deadline:break
                else:
                    while len(tickets)+len(self.active)<16:
                        try:ticket=self.queue.get_nowait()
                        except Empty:break
                        if ticket is None:closing=True;break
                        tickets.append(ticket)
                for ticket in tickets:self._submit(ticket)
                if self.active:
                    for output in self.engine.step():self._complete(output)
        except BaseException as exc:
            with self.lock:self.failure=exc
            if ticket is not None and not ticket[1].done():ticket[1].set_exception(exc)
            for ((request,future,enqueued),submitted) in self.active.values():
                if not future.done():future.set_exception(exc)
            # A submission error can leave other tickets in this same wave.
            for item in tickets:
                if not item[1].done():item[1].set_exception(exc)
            while True:
                try:item=self.queue.get_nowait()
                except Empty:break
                if item is not None and not item[1].done():item[1].set_exception(exc)
