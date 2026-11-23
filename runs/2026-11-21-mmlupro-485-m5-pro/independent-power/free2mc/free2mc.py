"""Draft (not approved for use): turn a free-response numeric question into a 4-option numeric MC item.

Rule frozen here, before any model output on the target pool (revision 2; revision 1 leaked the answer, see
heuristic_audit.py: the gold was the centre of all distractor relations 99.9% of the time):
  * the 4 options form an arithmetic progression g + d*(k - r), k = 0..3, so every option relates to its neighbours
    the same way; the gold's size rank r is drawn uniformly by SHA-256 of the question id, the step d from a small
    magnitude-dependent set (1, 2, 3, 5, 10 and ~g/10, ~g/4 rounded to 1-2-5; quarter/half steps for non-integers)
  * constraints: non-negative options when g >= 0; at most 2 decimals; integer gold -> integer options and
    non-integer gold -> non-integer options (no type giveaway); 4 distinct labels; otherwise the next (r, d) in
    hash order; if nothing fits the item is dropped (never patched by hand); non-negative golds too small
    to sit at the top rank for any step (e.g. 0, 1, 2) are dropped, so size rank stays uniform
  * display order is a SHA-256-seeded shuffle
  * prompt format matches the project's numeric panels: "<question> Answer choices are a, b, c, d. Give the numerical value."
Exposure screen: drop an item if its word-trigram Jaccard overlap with any previously used prompt is >= 0.85.
"""
from fractions import Fraction
import hashlib
import re

CHOICES = " Answer choices are "
SUFFIX = ". Give the numerical value."


def fmt(x):
    x = Fraction(x).limit_denominator(100)
    if x.denominator == 1:
        return str(x.numerator)
    s = f"{float(x):.2f}".rstrip("0").rstrip(".")
    return s


def two_decimals(x):
    return (Fraction(x) * 100).denominator == 1


def nice(x):
    """Round a positive step to 1, 2 or 5 times a power of ten (>= 1)."""
    x = max(Fraction(1), Fraction(x))
    p = Fraction(1)
    while p * 10 <= x:
        p *= 10
    return max((m * p for m in (1, 2, 5, 10) if m * p <= x), default=p)


def steps(g):
    if g.denominator == 1:
        base = [1, 2, 3, 5, 10]
        if abs(g) >= 20:
            base += [nice(abs(g) / 10), nice(abs(g) / 4)]
    else:
        base = [Fraction(1, 4), Fraction(1, 2), 1, 2, 5]
    return [Fraction(b) for b in dict.fromkeys(base)]


def keyed_order(key, items):
    return sorted(items, key=lambda it: hashlib.sha256(f"{key}|{it}".encode()).hexdigest())


def to_mc(qid, question, gold):
    """Options = arithmetic progression g + d*(k - r), k = 0..3; gold rank r and step d chosen by SHA-256 of the id."""
    g = Fraction(str(gold))
    if g >= 0 and not any(g - 3 * d >= 0 for d in steps(g)):
        return None  # too small for a top-rank placement: keeping it would make "smallest option" a shortcut
    for r in keyed_order("free2mc-rank/" + qid, [0, 1, 2, 3]):
        for d in keyed_order("free2mc-step/" + qid, steps(g)):
            vals = [g + d * (k - r) for k in range(4)]
            if g >= 0 and min(vals) < 0:
                continue
            if not all(two_decimals(v) for v in vals):
                continue
            if g.denominator == 1 and any(v.denominator != 1 for v in vals):
                continue
            if g.denominator != 1 and any(v.denominator == 1 for v in vals):
                continue  # a non-integer gold must not stand out among integers either
            labels = [fmt(v) for v in keyed_order("free2mc-order/" + qid, vals)]
            if len(set(labels)) == 4:
                return dict(id=qid, question=question.strip() + CHOICES + ", ".join(labels) + SUFFIX,
                            answer=fmt(g), options=labels, step=fmt(d), rank=r)
    return None


def trigrams(text):
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}


def exposed(prompt, previous, threshold=0.85):
    t = trigrams(prompt)
    for p in previous:
        u = trigrams(p)
        if t and u and len(t & u) / len(t | u) >= threshold:
            return True
    return False
