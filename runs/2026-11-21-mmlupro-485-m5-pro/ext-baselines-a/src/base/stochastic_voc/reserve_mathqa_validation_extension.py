"""Reserve the remaining independent MathQA questions before choosing a policy."""

from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from stochastic_voc import prepare_mathqa_validation_replication as prior
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from voc_controller.pipeline import read_jsonl


NAME = 'mathqa-official-validation-extension-v1'
ROOT = prior.ROOT.with_name(NAME)
LIMIT = 896
MINIMUM = 768


def run():
    if ROOT.exists():
        raise FileExistsError(ROOT)
    source = prior.mathqa
    assert digest(source.SOURCE)==source.SOURCE_SHA
    prior_cohorts = (source.COHORT,prior.prior.COHORT,prior.latest.COHORT,prior.ROOT/'cohort512.jsonl')
    used = {r['id'] for p in prior_cohorts for r in read_jsonl(p)}
    with ZipFile(source.SOURCE) as z:
        splits = {key:json.loads(z.read(key+'.json')) for key in ('dev','train','test')}
    groups = set()
    for q in used:
        key,offset = q.split(':')[-2:]
        groups.add(source.exposure.signature(splits[key][int(offset)]['Problem']))
    cross = {' '.join(e['Problem'].casefold().split()) for key in ('train','test') for e in splits[key]}
    candidates = []
    for i,item in enumerate(splits['dev']):
        q = f'mathqa:dev:{i}'
        body = ' '.join(item['Problem'].split())
        group = source.exposure.signature(body)
        if q in used or group in groups or body.casefold() in cross:
            continue
        labels = source.numeric_options(item['options'])
        correct = item['correct'].strip().lower()
        if labels and correct in labels:
            text = body+' Answer choices are '+', '.join(t for t,_ in labels.values())+'. Give the numerical value.'
            candidates.append((group,source.exposure.signature(text),
                               dict(id=q,question=text,answer=str(labels[correct][1]),grader='numeric_v2')))
    aliases,nfiles = source.corpus_aliases({g for first,second,_ in candidates for g in (first,second)})
    picked = []
    order = sorted(candidates,key=lambda x:sha256(f"{NAME}|{x[2]['id']}".encode()).digest())
    for group,rendered,item in order:
        if group not in groups and group not in aliases and rendered not in aliases:
            picked.append(item)
            groups.add(group)
    count = min(LIMIT,len(picked))//8*8
    if count<MINIMUM:
        raise ValueError(f'Eligible questions after exposure filtering: {len(picked)}')
    ROOT.mkdir()
    file = ROOT/f'cohort{count}.jsonl'
    file.write_text(''.join(json.dumps(q)+'\n' for q in picked[:count]))
    result = dict(created=utc(), author_split='dev.json', eligible=len(picked), questions=count,
        earlier_question_ids_excluded=len(used), local_files_examined=nfiles, reader_scope='Exposure only',
        excludes_exact_bodies_and_local_aliases=True, program_or_policy_selected=False,
        shared_confirmation80_opened=False, model_execution=False,
        cohort_sha256=digest(file), previous_cohorts_sha256={str(p):digest(p) for p in prior_cohorts},
        dataset_sha256=source.SOURCE_SHA, selector_sha256=digest(Path(__file__)))
    write(ROOT/'EXPOSURE_AUDIT.json',result)
    print(json.dumps(dict(questions=count,eligible=len(picked),earlier=len(used),examined=nfiles),indent=2))


if __name__=='__main__':
    run()
