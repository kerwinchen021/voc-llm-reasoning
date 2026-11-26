"""Cheap complete drafts followed by an optional verification or independent solve."""

import math
from fractions import Fraction
import re

import numpy as np

from voc_baseline.grading import extract_answer, numeric_value
from voc_baseline.inference import derived_seed
from voc_controller.state import verification


CAPS = {'DRAFT': 160, 'VERIFY': 192, 'RESTART': 160}
OPTIONS = ('STOP', 'VERIFY', 'RESTART', 'ORIGINAL')
FORMAT = r'Use a few short calculation lines. End with a single numeric answer in \boxed{...}.'


def make_request(backend, question, branch, seed, draft=None):
    if branch == 'VERIFY':
        claim = verification(draft['text'])
        feedback = (f"Arithmetic check: {claim['claim']}; computed left side {claim['computed_left']}; "
                    f"valid={claim['valid']}." if claim else 'Check the calculation independently.')
        prompt = (f'{question}\n\nCheck the draft below against the question. Correct its calculation '
                  f'or interpretation if needed. {feedback}\nDraft:\n{draft["text"]}\n\n{FORMAT}')
    elif branch == 'RESTART':
        prompt = f'{question}\n\nSolve independently using a fresh calculation. {FORMAT}'
    else:
        prompt = f'{question}\n\nSolve completely and check your arithmetic. {FORMAT}'
    return (backend.prepare_control(prompt), CAPS[branch], derived_seed(seed, branch, 'draft'), False)


def output(request, generation):
    return dict(text=generation.text, token_ids=generation.token_ids, finish_reason=generation.finish_reason,
                input_tokens=len(request[0]), generation_s=generation.elapsed_s)


def answer(text):
    extracted = extract_answer(text)
    if extracted is None:
        return None
    try:
        return numeric_value(extracted)
    except ValueError:
        return None


def available(draft):
    return [name for name in OPTIONS if (
        (name != 'STOP' or answer(draft['text']) is not None)
        and (name != 'VERIFY' or bool(draft['text'].strip())))]


def vector(question, draft):
    text = draft['text']
    value = answer(text)
    claim = verification(text)
    equality = claim is not None
    valid = equality and claim['valid']
    return np.asarray([
        math.log1p(len(question)), math.log1p(len(re.findall(r'\d+', question))),
        math.log1p(len(draft['token_ids'])), math.log1p(len(re.findall(r'\d+', text))),
        math.log1p(text.count('\n')), math.log1p(text.count('=')),
        float(draft['finish_reason'] == 'length'), float(value is not None), float(equality), float(valid),
        float(equality and value == Fraction(claim['computed_left'])),
        float(bool(re.search(r'\b(?:remaining|left|total|each)\b', question, flags=re.IGNORECASE))),
    ])


def scores(model, question, draft):
    features = vector(question, draft)
    x = np.r_[1., (features - model['mean']) / model['scale']]
    actions = available(draft)
    probe = len(draft['token_ids'])
    quality = {a: float(np.clip(x @ model['quality'][a], -1., 1.)) for a in actions}
    cost = {a: probe if a == 'STOP' else probe + float(np.clip(x @ model['tokens'][a], 0., 5000.))
            for a in actions}
    return quality, cost


def choose(estimate, recipe):
    quality, cost = estimate
    affordable = {action: gain for action, gain in quality.items()
                  if action == 'ORIGINAL' or gain >= recipe['min_gain']}
    return max(affordable, key=lambda a: affordable[a] - recipe['price'] * cost[a] / 1024.
               - (recipe['verify_margin'] if a == 'VERIFY' else 0.))
