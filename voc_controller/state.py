from __future__ import annotations

import ast
import hashlib
import json
import math
import operator
import re
import time
from dataclasses import asdict, dataclass
from fractions import Fraction

from voc_baseline.inference import Generation, derived_seed

ACTIONS = ('STOP', 'CONTINUE', 'VERIFY', 'RESTART')
VERIFICATION_PROTOCOL = 2
FEATURES = ('reasoning_tokens', 'remaining_tokens', 'question_chars', 'reasoning_chars',
            'digit_count', 'equal_count', 'newline_count', 'uncertainty_count',
            'ended', 'verification_available')


@dataclass(frozen=True)
class State:
    problem_id: str
    question: str
    prompt: tuple[int, ...]
    reasoning: tuple[int, ...]
    text: str
    finish_reason: str
    remaining: int
    prefix_seed: int
    prefix_s: float
    prefix_wall_s: float = 0.0

    @property
    def id(self):
        # Includes actual tokens and budget, not just a regenerated text prefix.
        payload = [self.problem_id, self.prompt, self.reasoning, self.remaining, self.prefix_seed]
        return hashlib.sha256(json.dumps(payload).encode()).hexdigest()

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, row):
        return cls(**{**row, 'prompt': tuple(row['prompt']), 'reasoning': tuple(row['reasoning'])})


def checkpoint(backend, problem, tokens, remaining, seed):
    start = time.perf_counter()
    prompt = backend.prepare(problem.question)
    gen = backend.generate(prompt, tokens, derived_seed(seed, problem.id, 'checkpoint'), reasoning=True)
    if len(gen.token_ids) > tokens:
        raise ValueError('Backend exceeded checkpoint budget')
    if gen.finish_reason == 'eos':
        raise ValueError('Premature EOS: no valid reasoning checkpoint')
    return State(problem.id, problem.question, tuple(prompt), tuple(gen.token_ids),
                 gen.text, gen.finish_reason, remaining, seed, gen.elapsed_s, time.perf_counter()-start)


# Restrict verification to bounded rational arithmetic. No eval, shell, Python code,
# arbitrary function calls, symbolic claims or execution of model-produced code.
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv}


def arithmetic(expression):
    if len(expression) > 120 or not re.fullmatch(r'[\d\s.()+*/-]+', expression):
        raise ValueError('Unsupported arithmetic')
    tree = ast.parse(expression.strip(), mode='eval')
    if sum(1 for _ in ast.walk(tree)) > 60:
        raise ValueError('Expression too large')

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = Fraction(str(node.value))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        elif isinstance(node, ast.BinOp) and type(node.op) in OPS:
            value = OPS[type(node.op)](visit(node.left), visit(node.right))
        else:
            raise ValueError('Unsupported syntax')
        if abs(value.numerator) > 10**30 or value.denominator > 10**30:
            raise ValueError('Arithmetic magnitude limit')
        return value

    return visit(tree.body)


def verification_v1(text):
    """Check the last eligible standalone equality; never use the gold answer."""
    for line in reversed(text.splitlines()):
        if line.count('=') != 1:
            continue
        left, right = line.strip().split('=')
        try:
            a, b = arithmetic(left), arithmetic(right)
            return {'claim': line.strip(), 'valid': a == b, 'computed_left': str(a),
                    'claimed_right': str(b)}
        except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
            continue
    return None


def normalize_math(text):
    """Normalize notation only; unknown functions/variables remain unsupported."""
    text = text.translate(str.maketrans({'×': '*', '÷': '/', '−': '-', '–': '-'}))
    for old, new in ((r'\times', '*'), (r'\cdot', '*'), (r'\div', '/'),
                     (r'\left', ''), (r'\right', ''), (r'\,', ''),
                     (r'\!', ''), (r'\%', '%'), (r'\(', ''), (r'\)', ''),
                     (r'\[', ''), (r'\]', '')):
        text = text.replace(old, new)
    fraction = re.compile(r'\\(?:dfrac|tfrac|frac)\s*\{([^{}]{1,80})\}\s*\{([^{}]{1,80})\}')
    for _ in range(8):
        updated = fraction.sub(r'((\1)/(\2))', text)
        if updated == text:
            break
        text = updated
    text = re.sub(r'\\boxed\s*\{([^{}]{1,120})\}', r'(\1)', text)
    text = re.sub(r'(?<=\d),(?=\d{3}(?:\D|$))', '', text)
    text = re.sub(r'(?<![\w.])(\d+(?:\.\d+)?|\.\d+)\s*%', r'(\1/100)', text)
    return text.translate(str.maketrans('', '', '$£€'))


def verification(text):
    """Check the last complete numeric equality, including inline/LaTeX claims.

    Only bounded rational AST arithmetic is executed. Prose around a claim may
    be ignored, but unsupported math must not become a partial numeric claim.
    """
    for line in reversed(normalize_math(text).splitlines()):
        if len(line) > 4096:
            continue
        for match in reversed(list(re.finditer('=', line))):
            before, after = line[:match.start()], line[match.end():]
            lhs = re.search(r'[\d\s.()+*/-]+$', before)
            rhs = re.match(r'[\d\s.()+*/-]+', after)
            if lhs is None or rhs is None:
                continue
            left, right = lhs[0].strip(), rhs[0].strip()
            prefix, suffix = before[:lhs.start()].rstrip(), after[rhs.end():]
            if not left or not right or '..' in left + right:
                continue
            # A sentence period after a decimal is punctuation, not a second dot.
            right = right.removesuffix('.')
            if prefix:
                if prefix[-1] in '^\\[]{}<>!_,' or (prefix[-1].isalnum() and
                        (not lhs[0][0].isspace() or left[0] in '(+-')):
                    continue
            if suffix and (suffix[0] in '^\\[]{}<>!_' or
                           (suffix[0].isalnum() and not rhs[0][-1].isspace()) or
                           re.match(r',\s*\d', suffix)):
                continue
            try:
                a, b = arithmetic(left), arithmetic(right)
                return {'claim': f'{left} = {right}', 'valid': a == b,
                        'computed_left': str(a), 'claimed_right': str(b),
                        'parser_version': VERIFICATION_PROTOCOL}
            except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
                continue
    return None


def eligible(state, step, answer_budget, actions=ACTIONS):
    result = ['STOP'] if state.remaining >= answer_budget else []
    if state.finish_reason == 'length' and state.remaining >= step + answer_budget:
        result += ['CONTINUE', 'RESTART']
        if verification(state.text) is not None:
            result += ['VERIFY']
    return [a for a in ACTIONS if a in result and a in actions]


def features(state, verification_protocol=VERIFICATION_PROTOCOL):
    verifier = verification_v1 if verification_protocol == 1 else verification
    text = state.text.lower()
    raw = [len(state.reasoning), state.remaining, len(state.question), len(state.text),
           sum(c.isdigit() for c in text), text.count('='), text.count('\n'),
           sum(text.count(w) for w in ('perhaps', 'maybe', 'uncertain', 'wait', 'mistake')),
           int(state.finish_reason != 'length'), int(verifier(state.text) is not None)]
    return [math.log1p(x) for x in raw]
