"""Test whether the paired finding depends on nearly identical wordings."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from stochastic_voc import mathqa_validation_extension_online as study
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.prepare_roundoff_mathqa import SOURCE, SOURCE_SHA, exposure
from stochastic_voc.verify_gate_bridge import verify_inputs
from voc_controller.pipeline import read_jsonl


REG = study.ROOT/'NEAR_DUPLICATE_ADDENDUM.json'
NEIGHBORS = study.ROOT/'NEAREST_PROMPTS.json'
OUT = study.OUTPUT/'NEAR_DUPLICATE_SENSITIVITY.json'
CUTOFF = .85


def read(path):
    return json.loads(Path(path).read_text())


def trigrams(text):
    tokens = exposure.signature(text).split()
    return set(zip(tokens,tokens[1:],tokens[2:]))


def nearest(sources, targets):
    inverted = defaultdict(list)
    width = {}
    for key, body in sources.items():
        width[key] = len(body)
        for gram in body:
            inverted[gram].append(key)
    result = {}
    for query, value in targets.items():
        counts = Counter()
        for gram in value:
            counts.update(inverted[gram])
        counts.pop(query,None)
        weight = lambda item:item[1]/(len(value)+width[item[0]]-item[1])
        if counts:
            best = max(counts.items(),key=lambda item:(weight(item),item[0]))
            result[query] = [best[0],weight(best)]
        else:
            result[query] = [None,0.]
    return result


def register():
    if REG.exists():
        raise FileExistsError(REG)
    state = read(study.OUTPUT/'manifest.json')
    assert state['status']=='running' and not (study.OUTPUT/'AUDIT.json').exists()
    plan = verify_inputs(study.REG,digest(study.REG))
    assert digest(SOURCE)==SOURCE_SHA
    cohort = study.ROOT/f'cohort{len(plan["ids"])}.jsonl'
    earlier_paths = [Path(p) for p in read(study.ROOT/'EXPOSURE_AUDIT.json')['previous_cohorts_sha256']]
    older_ids = {row['id'] for p in earlier_paths for row in read_jsonl(p)}
    with ZipFile(SOURCE) as corpus:
        raw = {name:json.loads(corpus.read(name+'.json')) for name in ('train','dev','test')}
    train = {f'mathqa:train:{i}':trigrams(row['Problem']) for i,row in enumerate(raw['train'])}
    earlier = {}
    for q in older_ids:
        _,source,i = q.split(':')
        earlier[q] = trigrams(raw[source][int(i)]['Problem'])
    held = {row['id']:trigrams(row['question'].rsplit(' Answer choices are ',1)[0]) for row in read_jsonl(cohort)}
    assert set(held)==set(plan['ids']) and not (set(held)&set(earlier))
    neighbors = {name:nearest(data,held) for name,data in (
        ('training',train),('earlier_evaluation',earlier),('same_evaluation',held))}
    high = {q for q in held if any(points[q][1]>=CUTOFF for points in neighbors.values())}
    write(NEIGHBORS,dict(near_duplicate_cutoff=CUTOFF,neighborhoods=neighbors,flagged_ids=sorted(high)))
    files = (SOURCE,study.REG,cohort,NEIGHBORS,Path(__file__),Path(exposure.__file__),*earlier_paths)
    write(REG,dict(locked=utc(),states_completed=state['states'],outcomes_opened=False,
        questions=len(held),flagged_questions=len(high),cutoff=CUTOFF,
        design='Normalize visible numbers and punctuation and compare word trigram Jaccard similarity. '
               'Flag a question if any author training question, earlier evaluation question or another '
               'question in the same cohort has similarity at least 0.85. Report the all-question primary '
               'result and a sensitivity analysis on unflagged questions with both seeds. No outcomes '
               'or labels enter this comparison and no execution changes result.',
        sha256={str(p):digest(p) for p in files}))
    print(json.dumps(dict(questions=len(held),high_overlap=len(high),
        by_source={label:sum(scores[q][1]>=CUTOFF for q in held) for label,scores in neighbors.items()})))


def audit():
    frozen = verify_inputs(REG,digest(REG))
    plan = verify_inputs(study.REG,digest(study.REG))
    measured = read(study.OUTPUT/'AUDIT.json')
    flagged = set(read(NEIGHBORS)['flagged_ids'])
    blocks = np.zeros((len(plan['ids'])//8,2,2,3))
    for i,(path,ids,seed) in enumerate(study.groups(plan)):
        assert digest(path)==measured['batch_hashes'][str(path)]
        payload = read(path)
        assert payload['ids']==ids and payload['seed']==seed
        arms = [payload['arms'][a]['rows'] for a in study.prior.ARMS]
        assert all([r['problem_id'] for r in arm]==ids for arm in arms)
        for q,base,candidate in zip(ids,*arms,strict=True):
            active = [q in flagged,q not in flagged]
            costs = np.asarray([candidate['correct']-base['correct'],
                base['output_tokens'],candidate['output_tokens']])
            for bucket,use in enumerate(active):
                if use:
                    blocks[i//2,bucket,i%2] += costs
    question_counts = [len(flagged),len(plan['ids'])-len(flagged)]
    assert question_counts[0]==frozen['flagged_questions']
    sample_sizes = np.zeros((len(plan['ids'])//8,2))
    for i in range(len(sample_sizes)):
        tagged = sum(q in flagged for q in plan['ids'][i*8:(i+1)*8])
        sample_sizes[i] = tagged,8-tagged
    assert sample_sizes.sum(axis=0).tolist()==question_counts
    rng = np.random.default_rng(102089)
    index = rng.integers(len(blocks),size=(20000,len(blocks)))
    report = {}
    for j,label in enumerate(('flagged','unflagged')):
        if question_counts[j]==0:
            continue
        total = blocks[:,j].sum(axis=(0,1))
        sample = blocks[:,j].sum(axis=1)[index].sum(axis=1)
        size = 2*sample_sizes[:,j][index].sum(axis=1)
        valid = size>0
        accuracy = total[0]/(2*question_counts[j])
        report[label] = dict(questions=question_counts[j],accuracy_delta=float(accuracy),
            seed_accuracy_deltas=(blocks[:,j,:,0].sum(axis=0)/question_counts[j]).tolist(),
            accuracy_ci95=np.quantile(sample[valid,0]/size[valid],[.025,.975]).tolist(),
            generated_token_saving=float(1-total[2]/total[1]),
            token_saving_ci95=np.quantile(1-sample[valid,2]/sample[valid,1],[.025,.975]).tolist())
    proof = dict(cutoff=CUTOFF,questions=len(plan['ids']),results=report,
        source_sha256=digest(study.OUTPUT/'AUDIT.json'),addendum_sha256=digest(REG))
    write(OUT,proof)
    print(json.dumps(proof,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('register','audit'))
    {'register':register,'audit':audit}[parser.parse_args().mode]()
