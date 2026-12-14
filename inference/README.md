# Shared inference

`voc_baseline/inference.py` implements a frozen, single-device dense Qwen3
adapter. `runner.py` runs a reasoning phase followed by answer finalization
from the exact token prefix. Model and tokenizer use the same resolved Hub
snapshot. The effective revision, prompt template, token IDs, sampling
settings, device, dtype, and package versions are saved in each run.

Natural `</think>` ends reasoning before the cap. At the cap the solver
inserts a closing marker and starts the answer phase with a separate fixed
allowance. Premature model EOS before the thinking marker is retained as
an invalid answer. Both phases and repeated input processing are accounted
for. Runtime failures retain partial counts flagged as incomplete.

Real generation has not been executed here. The offline fixture validates
the harness using characters instead of model tokens; it is not an inference
backend for benchmarks. A local checkpoint without a Hub revision must be
archived separately to reproduce its weights.

The following action/checkpoint requirements remain future work:

Freeze one open-weight reasoning LLM. Record the model revision, prompt,
tokenized prefix, checkpoint position, decoding settings, and remaining
budget so continuations can be reproduced.

STOP finalizes an answer rather than merely truncating text. CONTINUE
resumes the saved prefix. VERIFY checks an eligible intermediate step using
Python/SymPy. RESTART changes strategy with explicitly documented state
retention and cost accounting.

The four actions must share consistent final-answer and cost conventions.
Verification execution should be isolated, with time/resource limits and
no access to credentials or arbitrary local files; this is an engineering
safety requirement, not an implemented feature.

Record incremental action costs as well as the complete solution cost,
including prefix generation, retries, restarts, and finalization.
