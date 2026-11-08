"""Planning bounds, not hardware throughput promises."""
from .pipeline import settings


def plan(path, tokens_per_second=None):
    config, spec = settings(path)
    n = config.data.limit
    if n is None:
        raise ValueError('Set data.limit to obtain a finite planning bound')
    actions = spec['actions']
    budgets = spec['remaining_budgets']
    per_state = sum(config.answer_budget + (0 if a == 'STOP' else spec['step_tokens'])
                    for budget in budgets for a in actions
                    if a == 'STOP' or budget >= spec['step_tokens']+config.answer_budget)
    prefix = n * len(config.seeds) * sum(spec['checkpoints'])
    rollout = n * len(config.seeds) * len(spec['checkpoints']) * spec['repeats'] * per_state
    result = {'problem_limit': n, 'max_states': n*len(config.seeds)*len(spec['checkpoints'])*len(budgets),
              'max_rollouts': n*len(config.seeds)*len(spec['checkpoints'])*spec['repeats']*sum(sum(a=='STOP' or budget>=spec['step_tokens']+config.answer_budget for a in actions) for budget in budgets),
              'max_generated_tokens': prefix+rollout,
              'note': 'Upper token bound assumes every action is eligible and no early termination. Excludes prefill time, downloads, failures/retries. VERIFY may be rare.'}
    if tokens_per_second is not None:
        if tokens_per_second <= 0:
            raise ValueError('tokens-per-second must be positive')
        result['generation_hours_scenario'] = (prefix+rollout)/tokens_per_second/3600
    return result
