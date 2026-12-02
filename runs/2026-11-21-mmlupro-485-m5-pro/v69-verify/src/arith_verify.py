"""Rational-arithmetic checker copied verbatim from voc_controller/state.py (Original70 VERIFY, protocol 2)."""
import ast, operator, re
from fractions import Fraction
VERIFICATION_PROTOCOL = 2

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


