"""Training-label batching only; evaluation continues with single-request timing."""
from concurrent.futures import Future
from queue import Empty, Queue
from threading import Thread
import time


class BatchingBackend:
    def __init__(self, backend):
        self.backend = backend
        self.queue = Queue()
        self.batch_sizes = []
        self.worker = Thread(target=self.run, daemon=True)

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *args):
        self.queue.put(None)
        self.worker.join()

    def generate(self, prefix, budget, seed, *, reasoning):
        future = Future()
        self.queue.put(((list(prefix), budget, seed, reasoning), future))
        return future.result()

    def run(self):
        while True:
            first = self.queue.get()
            if first is None:
                return
            batch = [first]
            deadline = time.monotonic()+.01
            while len(batch) < 16 and time.monotonic() < deadline:
                try:
                    next_item = self.queue.get(timeout=max(.0001, deadline-time.monotonic()))
                except Empty:
                    break
                if next_item is None:
                    raise RuntimeError('Batch backend closed with pending generation requests')
                batch.append(next_item)
            try:
                results = self.backend.generate_many([r[0] for r in batch])
                if len(results) != len(batch):
                    raise ValueError('Missing batched generations')
                self.batch_sizes.append(len(batch))
                for (_, future), result in zip(batch, results):
                    future.set_result(result)
            except BaseException as error:
                for _, future in batch:
                    future.set_exception(error)
