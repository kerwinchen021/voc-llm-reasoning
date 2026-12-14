"""A budgeted single-call self-assessment baseline, not a CoT2-Meta reproduction."""
import hashlib
import json
import re
import time

from voc_baseline.config import SamplingConfig
from voc_baseline.inference import derived_seed

PROMPT = '''Choose the next computation for a frozen mathematics solver.
Optimize probability of a correct final answer minus {penalty} per 1024 generated tokens.
STOP finalizes the current reasoning. CONTINUE allows up to 512 more reasoning tokens.
VERIFY checks an eligible arithmetic equality, then allows up to 512 reasoning tokens.
RESTART starts an alternative strategy with up to 512 reasoning tokens.
Every action permits a complete final answer of up to 4096 tokens.
Use only the question and current partial reasoning below. Available actions: {allowed}.
Reply with exactly one available action name, without explanation.

QUESTION:
{question}

CURRENT PARTIAL REASONING:
{reasoning}
'''


def descriptor(penalty=.1):
    spec = {'family': 'single_call_self_assessment', 'prompt': PROMPT, 'penalty': penalty,
            'max_control_tokens': 64, 'sampling': {'temperature': .7, 'top_p': .8, 'top_k': 20},
            'invalid_output_fallback': 'CONTINUE if eligible else STOP',
            'note': 'Training-free single-call baseline, not a faithful CoT2-Meta replication. Solver budget plus a common 64-token control reserve; all actual overhead counted.'}
    return {**spec, 'sha256': hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()}


def decide(backend, state, allowed, penalty=.1):
    started = time.perf_counter()
    prefix = backend.prepare_control(PROMPT.format(penalty=penalty, allowed=', '.join(allowed),
                                                    question=state.question, reasoning=state.text))
    generation = backend.generate(prefix, 64, derived_seed(state.prefix_seed, state.id, 'meta-control'),
                                   reasoning=False, sampling=SamplingConfig(.7, .8, 20))
    action = generation.text.strip()
    match = re.fullmatch(r'(STOP|CONTINUE|VERIFY|RESTART)[.!]?', action)
    valid = bool(match and match[1] in allowed)
    action = match[1] if valid else ('CONTINUE' if 'CONTINUE' in allowed else 'STOP')
    return {'action': action, 'controller_s': time.perf_counter()-started, 'predictions': {},
            'overhead': {'generated_tokens': len(generation.token_ids),
                         'input_tokens_submitted': len(prefix), 'inference_calls': 1},
            'meta': {'valid_action_output': valid, 'raw_text': generation.text,
                     'token_ids': generation.token_ids, 'finish_reason': generation.finish_reason}}
