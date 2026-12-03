"""Answer grading used by the archived MATH-500 evaluation.

The MATH path keeps the old branch's Math-Verify rule: only the final boxed
answer is read from prose, and malformed or missing answers count as wrong.
"""

import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Optional


@dataclass(frozen=True)
class Grade:
    correct: bool
    status: str
    prediction: Optional[str]


def extract_answer(text):
    positions = list(re.finditer(r"\\boxed\s*\{", text))
    if positions:
        start = positions[-1].end()
        depth = 1
        for i in range(start, len(text)):
            if text[i] == "{" and (i == 0 or text[i - 1] != "\\"):
                depth += 1
            elif text[i] == "}" and (i == 0 or text[i - 1] != "\\"):
                depth -= 1
                if depth == 0:
                    return text[start:i].strip() or None
        return None
    if "####" in text:
        return text.rsplit("####", 1)[1].strip() or None
    candidate = text.strip().strip("$")
    try:
        numeric_value(candidate)
        return candidate
    except ValueError:
        return None


def numeric_value(text):
    text = text.strip().replace("−", "-")
    text = text.replace(r"\,", "").replace(r"\!", "")
    text = text.strip("$").strip()
    text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
    fraction = re.fullmatch(
        r"([+-]?)\s*\\(?:dfrac|tfrac|frac)\s*\{\s*([+-]?\d+)\s*\}\s*\{\s*([+-]?\d+)\s*\}",
        text,
    )
    if fraction:
        sign, numerator, denominator = fraction.groups()
        try:
            value = Fraction(int(numerator), int(denominator))
        except ZeroDivisionError as exc:
            raise ValueError("Invalid numeric answer") from exc
        return -value if sign == "-" else value
    plain_fraction = re.fullmatch(r"([+-]?\d+)\s*/\s*([+-]?\d+)", text)
    if plain_fraction:
        try:
            return Fraction(int(plain_fraction[1]), int(plain_fraction[2]))
        except ZeroDivisionError as exc:
            raise ValueError("Invalid numeric answer") from exc
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", text):
        raise ValueError("Not a numeric answer")
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("Invalid numeric answer") from exc


def grade_answer(final_text, gold, grader):
    prediction = extract_answer(final_text)
    if prediction is None:
        return Grade(False, "invalid_answer", None)
    if grader == "numeric":
        target = numeric_value(gold)
        try:
            value = numeric_value(prediction)
        except ValueError:
            return Grade(False, "invalid_answer", prediction)
        return Grade(value == target, "ok", prediction)
    if grader != "math":
        raise ValueError("Unknown grader: " + grader)
    try:
        from math_verify import LatexExtractionConfig, parse, verify
    except ImportError as exc:
        raise RuntimeError("Install math-verify[antlr4_13_2]==0.9.0 to score MATH-500") from exc
    if re.sub(r"\s+", "", prediction) == re.sub(r"\s+", "", gold):
        return Grade(True, "ok", prediction)
    extraction = [LatexExtractionConfig()]
    target = parse("$" + gold + "$", extraction_config=extraction, fallback_mode="no_fallback")
    candidate = parse("$" + prediction + "$", extraction_config=extraction, fallback_mode="no_fallback")
    if not target:
        return Grade(False, "unresolved_gold", prediction)
    if not candidate:
        return Grade(False, "invalid_answer", prediction)
    return Grade(bool(verify(target, candidate)), "ok", prediction)
