"""Shared helpers: option matching and anytime answer read-out from archived generation text."""
from fractions import Fraction
import json
import re

NUM = re.compile(r"\\[dt]?frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}|(-?\d[\d,]*(?:\.\d+)?)(?:\s*/\s*(\d+(?:\.\d+)?))?")
BOX = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
CUES = re.compile(r"(answer is|final answer|therefore|thus|so the answer|so,? the|correct answer|=)\s*[^\n]{0,40}$", re.I)
HEDGE = re.compile(r"\b(wait|but|hmm|however|let me (?:check|verify|re)|actually|maybe|not sure|double-check|mistake)\b", re.I)


def frac(s):
    s = s.replace(",", "").strip().rstrip("%").strip()
    try:
        if "/" in s:
            a, b = s.split("/", 1)
            return Fraction(a.strip()) / Fraction(b.strip())
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def option_values(options):
    return [frac(o) for o in options]


def match(value, opts):
    if value is None:
        return None
    for i, o in enumerate(opts):
        if o is not None and abs(value - o) <= Fraction(1, 10**6) * max(1, abs(o)):
            return i
    return None


def numbers(text):
    for m in NUM.finditer(text):
        if m.group(1) is not None:
            v = frac(m.group(1) + "/" + m.group(2))
        elif m.group(4) is not None:
            v = frac(m.group(3) + "/" + m.group(4))
            if v is None:
                v = frac(m.group(3))
        else:
            v = frac(m.group(3))
        yield m.end(), v


def read_answer(text, opts):
    """Return (option index or None, kind) from generated text so far, string rules only."""
    boxes = BOX.findall(text)
    for b in reversed(boxes):
        i = match(frac(b), opts)
        if i is None:
            for _, v in numbers(b):
                i = match(v, opts)
                if i is not None:
                    break
        if i is not None:
            return i, "boxed"
    last = None
    for _, v in numbers(text):
        i = match(v, opts)
        if i is not None:
            last = i
    return (last, "mention") if last is not None else (None, "none")


def load(path):
    return [json.loads(line) for line in open(path)]
