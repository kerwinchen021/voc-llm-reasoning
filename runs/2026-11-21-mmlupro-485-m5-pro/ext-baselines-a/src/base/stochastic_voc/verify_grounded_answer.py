"""Normalize boxed expressions and verify terminal named calculations."""

import ast
import re

from stochastic_voc.verify_dependency_arithmetic import check_chain, cleaned_math
from stochastic_voc.verify_trace_arithmetic import operands, proven_values
from voc_baseline.grading import extract_answer, numeric_value
from voc_baseline.grading_v2 import grade_surface
from voc_controller.state import arithmetic, normalize_math


NAMED = re.compile(
    r'^\s*\$*\s*\\(?:text|mathrm)\s*\{([A-Za-z][A-Za-z /_-]{0,70})\}\s*='
    r'\s*([\d.()+*/ \t-]{1,120}?)\s*\$*\s*$', re.MULTILINE)


def grounded_value(expr, known):
    """Require a real expression and audit every operand before computing."""
    tree = ast.parse(expr, mode='eval').body
    if not isinstance(tree, ast.BinOp) or not operands(expr) <= known:
        raise ValueError('Expression lacks a grounded calculation')
    return arithmetic(expr)


def check_grounded(question, text):
    proof = check_chain(question, text)
    if proof is not None:
        return proof
    box = extract_answer(text)
    if box is None:
        return None
    normalized = normalize_math(text)
    known = proven_values(question, cleaned_math(text))
    try:
        if grade_surface(text, '0').status != 'ok':
            expr = normalize_math(box).strip()
            result = grounded_value(expr, known)
            return dict(text=r'\boxed{' + str(result) + '}', reason='boxed_expression',
                        witness=dict(expression=expr, result=str(result)))
        matches = list(NAMED.finditer(normalized))
        if len(matches) < 2 or '=' in normalized[matches[-1].end():]:
            return None
        last = matches[-1]
        alias = last[1].lower()
        boxed = numeric_value(box)
        if numeric_value(last[2]) != boxed:
            return None
        expressions = {m[2].strip() for m in matches[:-1] if m[1].lower() == alias}
        if len(expressions) != 1:
            return None
        expr, = expressions
        result = grounded_value(expr, known)
        if result != boxed:
            return dict(text=r'\boxed{' + str(result) + '}', reason='named_calculation',
                        witness=dict(alias=alias, expression=expr, claimed=str(boxed), result=str(result)))
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
        return None
    return None
