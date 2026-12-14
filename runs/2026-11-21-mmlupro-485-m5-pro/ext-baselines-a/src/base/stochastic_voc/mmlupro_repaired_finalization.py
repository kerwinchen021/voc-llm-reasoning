"""Apply a frozen STOP cue and verify invalid numerical finalizations."""

from stochastic_voc import mathqa_frozen_cue_gate as cue_gate
from stochastic_voc import mmlupro_numeric_control_online as base
from stochastic_voc import verify_tail_online as native
from voc_baseline.inference import derived_seed
from voc_controller.state import verification


class RequestLedger:
    """Count exactly the requests received by the model backend."""

    def __init__(self, backend):
        self.backend = backend
        self.submitted = 0
        self.generated = 0
        self.calls = 0

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def record(self, requests, generated):
        assert len(requests) == len(generated)
        self.submitted += sum(len(request[0]) for request in requests)
        self.generated += sum(len(row.token_ids) for row in generated)
        self.calls += len(generated)
        return generated

    def generate_many(self, requests):
        return self.record(requests, self.backend.generate_many(requests))

    def generate_to_box(self, requests, **kwargs):
        return self.record(requests, self.backend.generate_to_box(requests, **kwargs))


class CueExecution(base.parent.prior.AnswerCap):
    """Apply the cue only to the finalization request identified by the native action."""

    def __init__(self, backend, router, problems, frozen):
        super().__init__(backend, base.CAP)
        self.router = router
        self.problems = problems
        self.frozen = frozen
        self.suffix = backend.encode(cue_gate.CUE.SUFFIXES['equation_cue'])
        self.pending = {}
        self.applied = set()

    def predict(self, state, feasible_actions):
        chosen, values, details, seconds = self.router.predict(state, feasible_actions)
        if chosen == 'STOP':
            values_before = cue_gate.vector(self.problems[state.problem_id], state, values, self.frozen['cost_model'])
            if cue_gate.score(self.frozen, values_before)[0]:
                original_seed = derived_seed(state.prefix_seed, state.id, native.JOB + '-original')
                answer_seed = derived_seed(original_seed, state.id, 'answer')
                assert answer_seed not in self.pending
                self.pending[answer_seed] = state.problem_id
        return chosen, values, details, seconds

    def generate_many(self, requests):
        amended = []
        for prefix, budget, seed, reasoning, *rest in requests:
            if not reasoning and seed in self.pending:
                self.applied.add(self.pending.pop(seed))
                prefix = prefix + self.suffix
            amended.append((prefix, budget, seed, reasoning, *rest))
        return super().generate_many(amended)

    def account(self, rows):
        assert not self.pending
        for row in rows:
            if row['problem_id'] in self.applied:
                assert row['raw']['action'] == 'STOP' and row['raw']['answer']
                row['raw']['finalization_token_ids'] += self.suffix
                row['raw']['cost']['input_tokens_submitted'] += len(self.suffix)
                row['input_tokens_submitted'] += len(self.suffix)
                row['used_equation_cue'] = True


def repair(backend, rows, pairs):
    needs = []
    restarts = []
    for row, (problem, _) in zip(rows, pairs, strict=True):
        row['route'] = 'fallback'
        raw = row['raw']
        answer = raw['answer']
        if not answer:
            continue
        generated = answer['token_ids']
        capped = answer['finish_reason'] == 'length' and len(generated) == base.CAP
        natural = answer['finish_reason'] == 'eos'
        if not (capped or natural):
            continue
        text = answer['text']
        option = base.choice(problem, base.short.complete_box(text))
        if option:
            if capped:
                row.update(route='option_at_cap', terminal=option, correct=base.short.score(problem, option))
            continue
        if natural:
            row['rescue_at'] = 'invalid_eos'
            restarts.append((row, problem, [], None))
            continue
        state = row['original_state']
        prefix = (list(state['prompt'] + state['reasoning']) if raw['action'] == 'STOP'
                  else raw['intervention_prefix_token_ids'])
        row['rescue_at'] = 'cap'
        full = prefix + raw['finalization_token_ids'] + generated
        needs.append((row, problem, full, verification(text)))
    for case, verified in zip(needs, base.rescue(backend, needs), strict=True):
        row = case[0]
        row['ledger']['late'] = verified['tokens']
        row.update(route='late_verify', late_intervention=verified, correct=verified['correct'],
                   output_tokens=sum(row['ledger'].values()))
        if verified['accepted'] is None:
            restarts.append(case)
    for (row, _, _, _), restarted in zip(restarts, base.rescue(backend, restarts, restart=True), strict=True):
        row['ledger']['restart'] = restarted['tokens']
        route = 'early_eos_restart' if row['rescue_at'] == 'invalid_eos' else 'verify_then_restart'
        row.update(route=route, restart_branch=restarted, correct=restarted['correct'],
                   output_tokens=sum(row['ledger'].values()))
    return rows


def run(backend, router, pairs, *, frozen_cue=None):
    if frozen_cue is None:
        rows = base.short.original(base.parent.prior.AnswerCap(backend, base.CAP), router, pairs)
    else:
        treatment = CueExecution(backend, router, {p.id: p for p, _ in pairs}, frozen_cue)
        rows = base.short.original(treatment, treatment, pairs)
        treatment.account(rows)
    return repair(backend, rows, pairs)
