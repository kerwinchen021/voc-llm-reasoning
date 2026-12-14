"""Reserve a new MathQA validation-split cohort without running the reasoner."""

from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from stochastic_voc import mathqa_program_expansion_confirm as latest
from stochastic_voc import mathqa_program_retrieval_confirm as prior
from stochastic_voc import prepare_roundoff_mathqa as mathqa
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from voc_controller.pipeline import read_jsonl


NAME = 'mathqa-official-validation-replication-v1'
ROOT = latest.ROOT.with_name(NAME)
COUNT = 512


def reserve():
    if ROOT.exists():
        raise FileExistsError(ROOT)
    assert digest(mathqa.SOURCE)==mathqa.SOURCE_SHA
    with ZipFile(mathqa.SOURCE) as dataset:
        validation=json.loads(dataset.read('dev.json'))
        official_test=json.loads(dataset.read('test.json'))
        training=json.loads(dataset.read('train.json'))
    exact_other={' '.join(x['Problem'].casefold().split()) for x in (*training,*official_test)}
    earlier_ids = {row['id'] for p in (mathqa.COHORT,prior.COHORT,latest.COHORT) for row in read_jsonl(p)}
    observed = {mathqa.exposure.signature(official_test[int(q.rsplit(':',1)[1])]['Problem']) for q in earlier_ids}
    records=[]
    for i,e in enumerate(validation):
        body=' '.join(e['Problem'].split())
        group=mathqa.exposure.signature(body)
        if body.casefold() in exact_other or group in observed:
            continue
        opts=mathqa.numeric_options(e['options'])
        label=e['correct'].strip().lower()
        if opts and label in opts:
            full=body+' Answer choices are '+', '.join(t for t,_ in opts.values())+'. Give the numerical value.'
            records.append((group,dict(id=f'mathqa:dev:{i}',question=full,answer=str(opts[label][1]),grader='numeric_v2')))
    aliases,files=mathqa.corpus_aliases({g for g,_ in records}|{mathqa.exposure.signature(p['question']) for _,p in records})
    ordered=sorted(records,key=lambda a:sha256(f"{NAME}|{a[1]['id']}".encode()).digest())
    cases=[]
    for group,row in ordered:
        if group in observed or group in aliases or mathqa.exposure.signature(row['question']) in aliases:
            continue
        observed.add(group)
        cases.append(row)
    if len(cases)<COUNT:
        print(json.dumps(dict(eligible=len(cases),examined_files=files,cohort_reserved=False)))
        return
    ROOT.mkdir()
    file=ROOT/'cohort512.jsonl'
    file.write_text(''.join(json.dumps(row)+'\n' for row in cases[:COUNT]))
    evidence=dict(created=utc(),eligible=len(cases),questions=COUNT,examined_files=files,
        source_split='MathQA author dev.json',model_outputs_opened=False,
        excluded_prior_test_problem_ids=len(earlier_ids),source_sha256=digest(mathqa.SOURCE),
        exact_body_and_local_aliases_excluded=True,cohort_sha256=digest(file),
        scope='Reserve distinct numeric-choice problems from the author validation split. '
              'No policy, controller weights, budgets or model outputs are selected by this step.')
    write(ROOT/'EXPOSURE_AUDIT.json',evidence)
    print(json.dumps(evidence,indent=2))


if __name__=='__main__':
    reserve()
