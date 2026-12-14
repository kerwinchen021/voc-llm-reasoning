"""Verify a terminal calculation by checking its exact arithmetic and operands."""

import ast
from fractions import Fraction
import re

from stochastic_voc.verify_arithmetic_repair import repair
from voc_baseline.grading import extract_answer, numeric_value
from voc_controller.state import arithmetic, normalize_math, verification


NUMBER = re.compile(r'(?<!\w)[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?!\w)')


def operands(expression):
    def collect(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return {Fraction(str(node.value))}
        if isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant):
            sign = -1 if isinstance(node.op, ast.USub) else 1
            return {sign * Fraction(str(node.operand.value))}
        if isinstance(node, ast.UnaryOp):
            return collect(node.operand)
        if isinstance(node, ast.BinOp):
            return collect(node.left) | collect(node.right)
        raise ValueError('Expected an exact numeric expression')
    return collect(ast.parse(expression.strip(),mode='eval').body)


def proven_values(question,text):
    """Return literals stated in the problem and totals derived earlier in the answer."""
    numbers={Fraction(item) for item in NUMBER.findall(normalize_math(question)) if len(item)<=40}
    for line in text.splitlines():
        fact=verification(line)
        if not fact or not fact['valid']:
            continue
        left,right=fact['claim'].split(' = ',1)
        a,b=operands(left),operands(right)
        if a<=numbers or b<=numbers:
            numbers.add(Fraction(fact['computed_left']))
    return numbers


def check_terminal(question,text):
    """Produce a new boxed number only when the written answer supplies a checkable witness."""
    final=extract_answer(text)
    witness=verification(text)
    if final is None or witness is None:
        return None
    left,_=witness['claim'].split(' = ',1)
    known=proven_values(question,text)
    used=operands(left)
    if not used or not used<=known or len(list(ast.walk(ast.parse(left,mode='eval'))))<4:
        return None
    change=repair(text)
    if change is not None:
        return dict(text=change,reason='arithmetic',witness=witness)
    if not witness['valid']:
        return None
    try:
        numeric_value(final)
        return None
    except ValueError:
        pass
    normalized=normalize_math(final).strip()
    try:
        if arithmetic(normalized)!=Fraction(witness['computed_left']):
            return None
        if ast.dump(ast.parse(normalized,mode='eval'))!=ast.dump(ast.parse(left,mode='eval')):
            return None
    except (ValueError,SyntaxError,ZeroDivisionError,OverflowError):
        return None
    return dict(text=r'\boxed{'+witness['computed_left']+'}',reason='expression',witness=witness)
