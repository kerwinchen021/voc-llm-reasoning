"""Reserve numeric math questions from MMLU-Pro outside the MathQA template bank."""

from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import json
import re
from zipfile import ZipFile

import pyarrow.parquet as pq

from stochastic_voc import mathqa_extension_near_duplicates as overlap
from stochastic_voc import prepare_roundoff_mathqa as mathqa
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write


ROOT = Path('research/stochastic_voc/mmlupro-numeric-math-v1')
REVISION = 'b189ec765aa7ed75c8acfea42df31fdae71f97be'
PIN = Path('outputs/pinned-mmlu-pro')
TEST = PIN/'author-test.parquet'
VALIDATION = PIN/'author-validation.parquet'
REASONER_DATA = [Path(f'outputs/pinned-gsm8k/{part}.parquet') for part in ('train','test')]
HASHES = {
    TEST:'0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8',
    VALIDATION:'139423c23722e480c807ac4a191409a710cfce4eba744c1d641cf88e730e2078',
    mathqa.SOURCE:mathqa.SOURCE_SHA,
}


def scalar(option):
    text = option.strip()
    if text.startswith('$') and text.endswith('$'):
        text = text[1:-1].strip()
    text = re.sub(r'(?<=\d),(?=\d{3}(?:\D|$))','',text)
    if not mathqa.SCALAR.fullmatch(text):
        return None
    try:
        return Fraction(''.join(text.split()))
    except (ValueError,ZeroDivisionError):
        return None


def previous_prompts():
    prompts = {}
    with ZipFile(mathqa.SOURCE) as release:
        for partition in ('train','dev','test'):
            corpus = json.loads(release.read(partition+'.json'))
            for i,row in enumerate(corpus):
                prompts[f'mathqa:{partition}:{i}'] = overlap.trigrams(row['Problem'])
    for bank in REASONER_DATA:
        questions = pq.read_table(bank,columns=['question']).column('question').to_pylist()
        for i,question in enumerate(questions):
            prompts[f'gsm8k:{bank.stem}:{i}'] = overlap.trigrams(question)
    for row in pq.read_table(VALIDATION,columns=['question_id','question']).to_pylist():
        prompts[f'mmlupro:validation:{row["question_id"]}'] = overlap.trigrams(row['question'])
    return prompts


def run():
    if ROOT.exists():
        raise FileExistsError(ROOT)
    assert all(digest(path)==expected for path,expected in HASHES.items())
    records = pq.read_table(TEST,columns=['question_id','category','question','options','answer','answer_index']).to_pylist()
    pool = {}
    columns = {}
    for row in records:
        if row['category']!='math':
            continue
        values = [scalar(x) for x in row['options']]
        if len(values)<4 or None in values or len(set(values))!=len(values):
            continue
        q = f'mmlupro:test:{row["question_id"]}'
        assert q not in pool
        assert row['answer_index']==ord(row['answer'])-ord('A')
        stem = ' '.join(row['question'].split())
        columns[q] = overlap.trigrams(stem)
        question = stem+' Answer choices are '+', '.join(str(x) for x in values)+'. Give the numerical value.'
        pool[q] = dict(id=q,question=question,answer=str(values[row['answer_index']]),grader='numeric_v2')
    prior = previous_prompts()
    distances = overlap.nearest(prior,columns)
    order = sorted((q for q in pool if distances[q][1]<overlap.CUTOFF),
                   key=lambda q:sha256(('mmlupro-numeric-math-v1|'+q).encode()).digest())
    accepted, seen = [], []
    for q in order:
        body = columns[q]
        if all(len(body&other)<overlap.CUTOFF*len(body|other) for other in seen):
            accepted.append(q)
            seen.append(body)
    count = len(accepted)//8*8
    assert count>=256
    ROOT.mkdir()
    cohort = ROOT/f'cohort{count}.jsonl'
    cohort.write_text(''.join(json.dumps(pool[q])+'\n' for q in accepted[:count]))
    audit = dict(created=utc(),questions=count,qualified_numeric_choices=len(pool),prior_prompt_count=len(prior),
        low_overlap_before_within_panel_screen=len(order),unique_low_overlap=len(accepted),
        dataset='TIGER-Lab/MMLU-Pro',revision=REVISION,author_split='test',near_duplicate_cutoff=overlap.CUTOFF,
        cohort_sha256=digest(cohort),model_run=False,
        prompt_format='Preserve the original order and value of each displayed option. Request the numeric value '
                      'instead of the option letter. The adapted scalar subset has its own accuracy denominator.',
        excludes='Near matches to MathQA author train, validation and test, the GSM8K splits, MMLU-Pro development '
                 'prompts, and other admitted questions. Word trigrams are formed after masking numbers.',
        source_sha256={str(p):digest(p) for p in (*HASHES,*REASONER_DATA,Path(__file__),Path(overlap.__file__))})
    write(ROOT/'EXPOSURE_AUDIT.json',audit)
    print(json.dumps(audit,indent=2))


if __name__=='__main__':
    run()
