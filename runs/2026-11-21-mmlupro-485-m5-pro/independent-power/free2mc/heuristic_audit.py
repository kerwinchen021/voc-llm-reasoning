"""Answer-leak audit for free2mc: accuracy of simple no-reading heuristics (chance = 25%)."""
from fractions import Fraction
import random
from free2mc import to_mc

def rel(a, b):
    if a == b: return False
    tests = [a + 1 == b, a - 1 == b, a + 10 == b, a - 10 == b, 2 * a == b, a == 2 * b,
             a * Fraction(11, 10) == b, a * Fraction(9, 10) == b, b * Fraction(11, 10) == a, b * Fraction(9, 10) == a]
    if a.denominator == b.denominator == 1 and abs(a) >= 10:
        s = str(abs(a.numerator)); tests += [abs(b.numerator) == int(s[::-1]), abs(b.numerator) == int(s[:-2] + s[-1] + s[-2])]
    return any(tests)

def audit(golds):
    hits = {"most_connected": 0, "middle_by_size": 0, "random": 0}; n = 0
    rng = random.Random(0)
    for qid, g in golds:
        r = to_mc(qid, "Q?", g)
        if not r: continue
        v = [Fraction(o) for o in r["options"]]; gi = r["options"].index(r["answer"]); n += 1
        deg = [sum(rel(v[i], v[j]) or rel(v[j], v[i]) for j in range(4) if j != i) for i in range(4)]
        top = [i for i in range(4) if deg[i] == max(deg)]
        hits["most_connected"] += (gi in top) / len(top)
        srt = sorted(range(4), key=lambda i: v[i]); hits["middle_by_size"] += (gi in srt[1:3]) / 2
        hits["random"] += rng.randrange(4) == gi
    return {k: round(x / n, 3) for k, x in hits.items()}, n

if __name__ == "__main__":
    golds = [(f"x{i}{g}", g) for i in range(0, 3000) for g in (str(i), f"{i}.5")]
    print(audit(golds))
