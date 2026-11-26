"""Versioned numeric surface normalization; legacy numeric grading is unchanged."""
from __future__ import annotations

import ast
from fractions import Fraction
import operator
import re

from .grading import Grade, extract_answer, numeric_value


def exact_arithmetic(expression):
    if len(expression) > 120 or not re.fullmatch(r'[\d\s.()+*/-]+', expression):
        raise ValueError('Unsupported final equality')
    tree = ast.parse(expression.strip(), mode='eval')
    if sum(1 for _ in ast.walk(tree)) > 60:
        raise ValueError('Expression too large')
    operations = {ast.Add: operator.add, ast.Sub: operator.sub,
                  ast.Mult: operator.mul, ast.Div: operator.truediv}
    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            result = Fraction(str(node.value))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            result = visit(node.operand)*(-1 if isinstance(node.op, ast.USub) else 1)
        elif isinstance(node, ast.BinOp) and type(node.op) in operations:
            result = operations[type(node.op)](visit(node.left), visit(node.right))
        else:
            raise ValueError('Unsupported syntax')
        if abs(result.numerator) > 10**30 or result.denominator > 10**30:
            raise ValueError('Arithmetic magnitude limit')
        return result
    return visit(tree.body)


def grade_surface(text, gold):
    prediction = extract_answer(text)
    if prediction is None:
        return Grade(False, 'invalid_answer', None)
    candidate = re.sub(r'^(?:\\?[$£€])\s*', '', prediction.strip())
    try:
        if candidate.count('=') == 1:
            left, right = candidate.split('=')
            value = numeric_value(right)
            if exact_arithmetic(left) != value:
                raise ValueError('False equality')
        else:
            value = numeric_value(candidate)
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
        return Grade(False, 'invalid_answer', prediction)
    return Grade(value == numeric_value(gold), 'ok', prediction)
