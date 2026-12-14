"""Reserve MMLU-Pro problems whose numeric options require further normalization."""

from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re

from stochastic_voc import reserve_mmlupro_numeric_math as prior_math
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from voc_controller.pipeline import read_jsonl


ROOT = prior_math.ROOT.with_name('mmlupro-additional-scalar-forms-v1')
NORMAL_FORM = re.compile(r'([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*(?:\\times|×)\s*10\s*\^\s*(?:\{\s*([+-]?\d+)\s*\}|([+-]?\d+))')
LATEX_FRACTION = re.compile(r'([+-]?)\\(?:dfrac|tfrac|frac)\s*\{\s*([+-]?\d+)\s*\}\s*\{\s*([+-]?\d+)\s*\}')


def scalar(text):
    cleaned = text.strip().replace('−', '-').replace('–', '-').replace(r'\,', '')
    if cleaned.startswith('$') and cleaned.endswith('$'):
        cleaned = cleaned[1:-1].strip()
    elif re.match(r'^\$\s*[+-]?\d', cleaned):
        cleaned = cleaned[1:].strip()
    simple = prior_math.scalar(cleaned)
    if simple is not None:
        return simple
    if match := LATEX_FRACTION.fullmatch(cleaned):
        numerator, denominator = int(match[2]), int(match[3])
        if denominator:
            return Fraction(numerator if match[1] != '-' else -numerator, denominator)
    if match := NORMAL_FORM.fullmatch(cleaned):
        power = int(match[2] or match[3])
        if abs(power) <= 16:
            return Fraction(match[1]) * Fraction(10) ** power
    if re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)[eE][+-]?\d{1,2}', cleaned):
        return Fraction(cleaned)
    return None


def reserve():
    if ROOT.exists():
        raise FileExistsError(ROOT)
    assert all(digest(path) == expected for path, expected in prior_math.HASHES.items())
    previous = prior_math.previous_prompts()
    locked = set()
    stamps = []
    for name in ('mmlupro-numeric-math-v1', 'mmlupro-numeric-cross-subject-v1', 'mathbench-english-scalar-v1'):
        directory = ROOT.with_name(name)
        audit = directory / 'EXPOSURE_AUDIT.json'
        cohort, = directory.glob('cohort*.jsonl')
        assert digest(cohort) == json.loads(audit.read_text())['cohort_sha256']
        stamps.extend((audit, cohort))
        for row in read_jsonl(cohort):
            locked.add(row['id'])
            stem = row['question'].split(' Answer choices are ', 1)[0]
            previous[row['id']] = prior_math.overlap.trigrams(stem)
    records = prior_math.pq.read_table(prior_math.TEST, columns=[
        'question_id', 'category', 'question', 'options', 'answer', 'answer_index']).to_pylist()
    pool, features = {}, {}
    for row in records:
        q = f'mmlupro:test:{row["question_id"]}'
        if q in locked or all(prior_math.scalar(x) is not None for x in row['options']):
            continue
        options = [scalar(x) for x in row['options']]
        if len(options) < 4 or None in options or len(set(options)) != len(options):
            continue
        stem = ' '.join(row['question'].split())
        assert q not in pool and row['answer_index'] == ord(row['answer']) - ord('A')
        prompt = stem + ' Answer choices are ' + ', '.join(map(str, options)) + '. Give the numerical value.'
        pool[q] = dict(id=q, question=prompt, answer=str(options[row['answer_index']]),
                       grader='numeric_v2', category=row['category'], author_options=row['options'])
        features[q] = prior_math.overlap.trigrams(stem)
    scores = prior_math.overlap.nearest(previous, features)
    eligible = sorted((q for q in pool if scores[q][1] < prior_math.overlap.CUTOFF),
                      key=lambda q: sha256(f'{ROOT.name}|{q}'.encode()).digest())
    selected, seen = [], []
    for q in eligible:
        x = features[q]
        if all(len(x & y) < prior_math.overlap.CUTOFF * len(x | y) for y in seen):
            selected.append(pool[q])
            seen.append(x)
    ROOT.mkdir()
    cohort = ROOT / f'cohort{len(selected)}.jsonl'
    cohort.write_text(''.join(json.dumps(row) + '\n' for row in selected))
    sources = (Path(__file__), Path(prior_math.__file__), Path(prior_math.overlap.__file__),
               *prior_math.HASHES, *prior_math.REASONER_DATA, *stamps)
    audit = dict(created=utc(), author_release=prior_math.REVISION, questions=len(selected),
        eligible_new_scalar_forms=len(pool), categories=Counter(row['category'] for row in selected),
        previous_prompt_count=len(previous), low_overlap_before_within_panel_screen=len(eligible),
        cutoff=prior_math.overlap.CUTOFF, model_run=False, cohort_sha256=digest(cohort),
        scope='Include only questions requiring dollar notation, Unicode signs, exact LaTeX fractions '
              'or scientific notation normalization in at least one choice. The numeric values and '
              'choice ordering are preserved. Record every original displayed option. Screening uses '
              'the previous project corpora and excludes both earlier MMLU-Pro reservations.',
        source_sha256={str(p): digest(p) for p in sources})
    write(ROOT / 'EXPOSURE_AUDIT.json', audit)
    print({k: v for k, v in audit.items() if k != 'source_sha256'})


if __name__ == '__main__':
    reserve()
