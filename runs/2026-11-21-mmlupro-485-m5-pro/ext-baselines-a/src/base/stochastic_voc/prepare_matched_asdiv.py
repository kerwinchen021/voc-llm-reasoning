"""Select held-out ASDiv numeric word problems for the frozen-Q comparison."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import unicodedata
from xml.etree import ElementTree
from zipfile import ZipFile

from stochastic_voc.data import digest, write
from stochastic_voc.online import append
from voc_baseline.grading import numeric_value


PIN = Path('outputs/pinned-asdiv/author-release.zip')
REVISION = '55790e5270bb91ccfa5053194b25732534696b50'
SOURCE_SHA = '8f1fe4f6d5f170ec1e24ab78c244153c14c568b1bb2b1dad0324e71f37939a2d'
SLATE = Path('research/stochastic_voc/matched-randomness-v1-slate')
NUMBER = re.compile(r'\d+(?:[.,]\d+)*')
COUNT = 128


def signature(text):
    words = unicodedata.normalize('NFKC', text).casefold()
    return ' '.join(re.findall(r'[a-z]+|#', NUMBER.sub('#', words)))


def aliases(value, targets, seen):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ('question', 'problem') and isinstance(item, str):
                normalized = signature(item)
                if normalized in targets:
                    seen.add(normalized)
            elif key in ('training_questions', 'validation_questions') and isinstance(item, list):
                for question in item:
                    if isinstance(question, str) and (normalized := signature(question)) in targets:
                        seen.add(normalized)
            elif isinstance(item, (dict, list)):
                aliases(item, targets, seen)
    elif isinstance(value, list):
        for item in value:
            aliases(item, targets, seen)


def setup(output=SLATE, count=COUNT, namespace="matched-randomness-v1", previous_ids=()):
    if digest(PIN) != SOURCE_SHA:
        raise ValueError('Pinned ASDiv release hash differs')
    with ZipFile(PIN) as z:
        xml = next(name for name in z.namelist() if name.endswith('/dataset/ASDiv.xml'))
        problems = list(ElementTree.fromstring(z.read(xml)).iter('Problem'))
        source_ids = set()
        for name in z.namelist():
            if '/nfolds/asdiv-a/fold' in name and name.endswith('.txt'):
                source_ids.update(re.findall(r'nluds-\d+', z.read(name).decode()))
    assert len(problems) == 2305 and len(source_ids) > 1000
    svamp = json.loads(Path('outputs/pinned-svamp/SVAMP.json').read_text())
    old_bodies = {signature(r['Body']) for r in svamp}
    old_bodies.update(signature(p.findtext('Body')) for p in problems if p.attrib['ID'] in source_ids)
    previous_ids = {key.rsplit(':', 1)[-1] for key in previous_ids}
    previous_bodies = {signature(p.findtext('Body')) for p in problems if p.attrib['ID'] in previous_ids}
    candidates, counts = [], Counter()
    for p in problems:
        key = p.attrib['ID']
        body = ' '.join(p.findtext('Body').split())
        question = ' '.join(p.findtext('Question').split())
        group = signature(body)
        if group in previous_bodies:
            counts['previous_panel_body_group'] += 1
            continue
        if key in source_ids or group in old_bodies:
            counts['source_overlap_or_body_alias'] += 1
            continue
        if len(group.split()) < 5 or '?' not in question:
            counts['insufficient_body_or_nonquestion'] += 1
            continue
        answer = re.sub(r'\s+\([^()]*\)\s*$', '', p.findtext('Answer').strip())
        try:
            gold = numeric_value(answer)
        except ValueError:
            counts['non_scalar_or_unparsed_target'] += 1
            continue
        candidates.append(dict(id=f'asdiv:heldout:{key}', question=f'{body} {question}',
                               answer=str(gold), grader='numeric_v2', group=group))
    targets = {signature(row['question']) for row in candidates}
    seen = set()
    files = subprocess.check_output(['rg','--files','-uuu','research','configs','outputs','artifacts','work',
          '-g','*.json','-g','*.jsonl','-g','!**/site-packages/**','-g','!**/node_modules/**'], text=True).splitlines()
    for name in files:
        path = Path(name)
        if path.name == 'confirmation80.jsonl':
            continue
        try:
            with path.open() as handle:
                if path.suffix == '.json':
                    aliases(json.load(handle), targets, seen)
                else:
                    for line in handle:
                        if line.strip():
                            aliases(json.loads(line), targets, seen)
        except (ValueError, UnicodeDecodeError, FileNotFoundError):
            continue
    out, used = [], set()
    for row in sorted(candidates,key=lambda r:sha256((namespace+'|'+r['id']).encode()).hexdigest()):
        if signature(row['question']) in seen or row['group'] in used:
            continue
        used.add(row['group'])
        out.append({k:v for k,v in row.items() if k!='group'})
    assert len(out) >= count
    selected = out[:count]
    output.mkdir(exist_ok=False)
    with (output/f'cohort{count}.jsonl').open('x') as handle:
        for row in selected:
            append(handle,row)
    result = dict(commit=REVISION,archive_sha256=SOURCE_SHA,source='https://github.com/chaochun/nlu-asdiv-dataset',
                  license='CC BY-NC 4.0',source_questions=len(problems),excluded_asdiv_a_ids=len(source_ids),
                  files_scanned=len(files),exclusion_counts=dict(counts),known_question_aliases=len(seen),
                  excluded_previous_panel_body_groups=len(previous_bodies),
                  distinct_eligible_groups=len(out),ids=[r['id'] for r in selected],
                  duplicate_rule='Number-masked lowercase body groups. Exclude all official ASDiv-A IDs, matching ASDiv-A or SVAMP body groups, and normalized question aliases in project artifacts.',
                  modeling_scope='Questions held out of the project, with unknown reasoner pretraining exposure.',
                  untouched_gsm8k_confirmation80=True)
    write(output/'EXPOSURE_AUDIT.json',result)
    print({k:v for k,v in result.items() if k != 'ids'})


if __name__ == '__main__':
    setup()
