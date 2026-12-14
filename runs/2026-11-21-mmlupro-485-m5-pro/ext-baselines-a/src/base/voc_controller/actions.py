from __future__ import annotations

import time
from dataclasses import asdict, replace

from voc_baseline.grading import extract_answer, numeric_value
from voc_baseline.inference import Generation, derived_seed
from .state import eligible, verification


def execute(backend, state, action, step, answer_budget, seed, actions, *, compact_budget=0):
    """One intervention followed by forced finalization (a specified terminal policy).

    Inputs contain no gold labels. Continuations preserve exact checkpoint IDs;
    RESTART intentionally creates a new prompt with an explicit strategy cue.
    """
    if action not in eligible(state, step, answer_budget, actions):
        raise ValueError(f'Ineligible action: {action}')
    if type(compact_budget) is not int or not 0 <= compact_budget < answer_budget:
        raise ValueError('Compact budget must leave capacity for ordinary finalization')
    row = {'state_id': state.id, 'problem_id': state.problem_id, 'action': action,
           'seed': seed, 'status': 'runtime_error', 'error': None, 'answer': None,
           'continuation': None, 'verification': None, 'finalization_token_ids': [],
           'cost': {'generated_tokens': 0, 'input_tokens_submitted': 0,
                    'inference_calls': 0, 'inference_s': 0.0, 'tool_calls': 0,
                    'tool_s': 0.0, 'solver_s': 0.0, 'complete': False}}
    cost = row['cost']
    start = time.perf_counter()

    def generate(prefix, budget, phase, reasoning):
        cost['inference_calls'] += 1
        cost['input_tokens_submitted'] += len(prefix)
        gen = backend.generate(list(prefix), budget, derived_seed(seed, state.id, phase), reasoning=reasoning)
        cost['generated_tokens'] += len(gen.token_ids)
        cost['inference_s'] += gen.elapsed_s
        if len(gen.token_ids) > budget:
            raise ValueError('Backend exceeded action budget')
        return gen

    try:
        prefix = list(state.prompt + state.reasoning)
        reason = Generation(list(state.reasoning), state.text, state.finish_reason, 0)
        if action != 'STOP':
            if action == 'RESTART':
                prefix = backend.prepare(state.question + '\nUse a different solution strategy. Start over independently.')
            if action == 'VERIFY':
                tool_start = time.perf_counter()
                result = verification(state.text)
                cost['tool_calls'] = 1
                cost['tool_s'] = time.perf_counter() - tool_start
                row['verification'] = result
                feedback = f"\nArithmetic check: {result['claim']}; valid={result['valid']}; left side={result['computed_left']}. Reconsider this step if needed.\n"
                prefix += backend.encode(feedback)
            row['intervention_prefix_token_ids'] = prefix
            reason = generate(prefix, step, 'continuation', True)
            row['continuation'] = asdict(reason)
            prefix += reason.token_ids
            if reason.finish_reason == 'eos':
                row['status'] = 'premature_eos'
                cost['complete'] = True
                return row
        suffix = backend.finalization_suffix(reason)
        row['finalization_token_ids'] = suffix
        fallback_budget = answer_budget
        if compact_budget:
            prefill = r'The final answer is \boxed{'
            compact_suffix = suffix + backend.encode(prefill)
            compact = generate(prefix + compact_suffix, compact_budget, 'compact_answer', False)
            text = prefill + compact.text
            row['compact_attempt'] = dict(asdict(compact), prefill=prefill, suffix_token_ids=compact_suffix)
            answer = extract_answer(text)
            if answer is not None:
                try:
                    numeric_value(answer)
                except ValueError:
                    pass
                else:
                    row['answer'] = asdict(replace(compact, text=text))
                    row['finalization_token_ids'] = compact_suffix
                    row['status'] = 'generated'
                    cost['complete'] = True
                    return row
            fallback_budget -= len(compact.token_ids)
        final = generate(prefix + suffix, fallback_budget, 'answer', False)
        row['answer'] = asdict(final)
        row['status'] = 'generated'
        cost['complete'] = True
    except Exception as exc:
        row['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        cost['solver_s'] = time.perf_counter() - start
    return row
