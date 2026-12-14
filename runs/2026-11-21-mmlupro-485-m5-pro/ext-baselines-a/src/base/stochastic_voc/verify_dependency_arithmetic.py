"""Check a chain of grounded numeric equalities without another model call."""

import ast
from fractions import Fraction
import re

from stochastic_voc.verify_trace_arithmetic import NUMBER, check_terminal
from voc_baseline.grading import extract_answer, numeric_value
from voc_controller.state import OPS, normalize_math, verification


UNIT = re.compile(r'\\(?:text|mathrm|mathbf)\s*\{[A-Za-z \t/_-]{1,72}\}')
THOUSANDS = re.compile(r'(?<=\d),[ \t]*(?=\d{3}(?:\D|$))')


def cleaned_math(text):
    return THOUSANDS.sub('', UNIT.sub('', text)).replace('\\\\', '\n')


def interpreted(node, roots, derived):
    def literal(value):
        if value in roots:
            return value,False
        replacement=derived[value]
        return replacement,replacement!=value
    if isinstance(node,ast.Constant) and type(node.value) in (int,float):
        return literal(Fraction(str(node.value)))
    if isinstance(node,ast.UnaryOp):
        if not isinstance(node.op,(ast.UAdd,ast.USub)):
            raise ValueError('Unsupported unary operation')
        sign=-1 if isinstance(node.op,ast.USub) else 1
        if isinstance(node.operand,ast.Constant):
            return literal(sign*Fraction(str(node.operand.value)))
        value,revised=interpreted(node.operand,roots,derived)
        return sign*value,revised
    if isinstance(node,ast.BinOp):
        left,a=interpreted(node.left,roots,derived)
        right,b=interpreted(node.right,roots,derived)
        result=OPS[type(node.op)](left,right)
        if abs(result.numerator)>10**30 or result.denominator>10**30:
            raise ValueError('Arithmetic exceeds the bounded verifier')
        return result,a or b
    raise ValueError('The calculation must contain only grounded numeric arithmetic')


def propagate(question,text):
    cleaned=cleaned_math(text)
    terminal=verification(cleaned)
    final=extract_answer(text)
    if terminal is None or final is None:
        return None
    try:
        boxed=numeric_value(final)
    except ValueError:
        return None
    roots={Fraction(item) for item in NUMBER.findall(normalize_math(question)) if len(item)<=40}
    derived,conflicts={},set()
    for line in cleaned.splitlines():
        witness=verification(line)
        if not witness:
            continue
        left,right=witness['claim'].split(' = ',1)
        try:
            target=numeric_value(right.strip('() '))
            tree=ast.parse(left,mode='eval').body
            if not isinstance(tree,ast.BinOp):
                continue
            value,updated=interpreted(tree,roots,derived)
        except (KeyError,ValueError,ZeroDivisionError,SyntaxError,OverflowError):
            continue
        if witness['claim']==terminal['claim'] and target==boxed and updated and value!=boxed:
            return dict(text=r'\boxed{'+str(value)+'}',reason='dependency',witness=witness)
        if target in roots or target in conflicts:
            continue
        if target in derived and derived[target]!=value:
            conflicts.add(target)
            derived.pop(target)
        else:
            derived[target]=value
    return None


def check_chain(question,text):
    return propagate(question,text) or check_terminal(question,text)
