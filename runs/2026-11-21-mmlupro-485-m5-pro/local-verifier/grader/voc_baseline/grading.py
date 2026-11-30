from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Grade:
    correct: bool
    status: str
    prediction: str | None


def extract_answer(text: str) -> str | None:
    """Read only the final-answer phase; never mine reasoning for a lucky number."""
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
        return None  # A truncated box is invalid, even if earlier text has a number.
    if "####" in text:
        return text.rsplit("####", 1)[1].strip() or None
    # Also accept a bare number; prose with an incidental number is not an answer.
    candidate = text.strip().strip("$")
    try:
        numeric_value(candidate)
        return candidate
    except ValueError:
        return None


def numeric_value(text: str) -> Fraction:
    text = text.strip().replace("−", "-")
    text = text.replace(r"\,", "").replace(r"\!", "")
    text = text.strip("$").strip()
    # Remove only valid thousands separators, not arbitrary commas (e.g. tuples).
    text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
    fraction = re.fullmatch(
        r"([+-]?)\s*\\(?:dfrac|tfrac|frac)\s*\{\s*([+-]?\d+)\s*\}\s*\{\s*([+-]?\d+)\s*\}",
        text,
    )
    if fraction:
        sign, numerator, denominator = fraction.groups()
        try:
            # Construct from integers: Fraction('1/-2') is rejected, whereas
            # Fraction(1, -2) correctly normalizes the denominator's sign.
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


def ensure_graders(graders: set[str]) -> None:
    if "math" in graders:
        try:
            import math_verify  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("MATH-500 requires: pip install -e '.[math]'") from exc


def grade_answer(final_text: str, gold: str, grader: str) -> Grade:
    if grader == 'numeric_v2':
        from .grading_v2 import grade_surface
        return grade_surface(final_text, gold)
    prediction = extract_answer(final_text)
    if prediction is None:
        return Grade(False, "invalid_answer", None)
    if grader == "numeric":
        target = numeric_value(gold)  # Bad gold is a grader error, not a model error.
        try:
            value = numeric_value(prediction)
        except ValueError:
            return Grade(False, "invalid_answer", prediction)
        return Grade(value == target, "ok", prediction)
    if grader != "math":
        raise ValueError(f"Unknown grader: {grader}")
    from math_verify import LatexExtractionConfig, parse, verify

    # Exact text also supports textual MATH answers; symbolic equivalence uses
    # the upstream evaluator, with gold first and string fallback disabled.
    if re.sub(r"\s+", "", prediction) == re.sub(r"\s+", "", gold):
        return Grade(True, "ok", prediction)
    extraction = [LatexExtractionConfig()]
    target = parse(f"${gold}$", extraction_config=extraction, fallback_mode="no_fallback")
    candidate = parse(f"${prediction}$", extraction_config=extraction, fallback_mode="no_fallback")
    if not target:
        return Grade(False, "unresolved_gold", prediction)
    if not candidate:
        return Grade(False, "invalid_answer", prediction)
    return Grade(bool(verify(target, candidate)), "ok", prediction)
