"""Test late-action ranking across the two older MathQA panels without new generation."""

from fractions import Fraction
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from stochastic_voc import mathqa_earlier_cap_development as dev
from stochastic_voc import mathqa_validation_replication as held
from stochastic_voc.adapter import FrozenQAdapter
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.verify_gate_bridge import verify_inputs
from stochastic_voc.verify_tail_online import eligible
from voc_controller.state import State, verification


OUTPUT = dev.OUTPUT.with_name('stochastic-mathqa-late-rescue-transfer-v1-development')
TOKENIZER = Path('work/p12-qwen-fp16/tokenizer.json')
CAP = 768
TEMPERATURES = (0., .04, .16)
ACTIONS = ('STOP', 'CONTINUE', 'VERIFY', 'RESTART')
REG = OUTPUT/'REGISTRATION.json'


def register():
    OUTPUT.mkdir(exist_ok=True)
    if REG.exists():
        raise FileExistsError(REG)
    files = [Path(__file__), TOKENIZER, dev.REG, held.REG,
             *(p for label in dev.PANELS for p in sorted(dev.OUTPUT.glob(f'{label}-{CAP}-*.json')))]
    write(REG, dict(created=utc(), cap=CAP, temperatures=TEMPERATURES, data=list(dev.PANELS),
        design='Fit separate ridge heads to the observed paired action differences in correctness and '
               'generated tokens. Use one entire older panel for training and the other for testing, then '
               'reverse. Exclude the running 512-question independent experiment. The frozen Q stays read-only.',
        budget='Fit each policy penalty on its training panel only to the predicted mean incremental cost '
               'of uniform fixed randomization. Report realized expected generated costs on the other panel. '
               'This audit does not match measured latency.',
        sha256={str(p):digest(p) for p in files}))


def features(row, tokenizer, router, choices):
    state = State.from_dict(row['original_state'])
    action, estimates, _, _ = router.predict(state,eligible(state,512,4096))
    assert action == row['raw']['action']
    ids = row['raw']['answer']['token_ids'][:CAP]
    text = tokenizer.decode(ids,skip_special_tokens=True)
    check = verification(text)
    recent = ids[-256:]
    grams = [tuple(recent[i:i+4]) for i in range(len(recent)-3)]
    repeat = 1-len(set(grams))/len(grams)
    ranked = sorted(estimates.values(),reverse=True)
    return [ranked[0]-ranked[1], float(estimates.get('RESTART',0)-estimates.get('VERIFY',0)),
            float('VERIFY' in estimates and 'RESTART' in estimates), repeat, float(check is not None),
            float(check is not None and not check['valid']),
            float(check is not None and Fraction(check['computed_left']) in choices),
            *(float(action==name) for name in ACTIONS)]


def load(label, tokenizer, router):
    cohort, seeds, rows = dev.development.history(label)
    original = {(r['problem_id'],r['seed']):r for r in rows}
    choices = {r['id']:{Fraction(v) for v in dev.late.archive.numeric_choices(r['question']).values()}
               for r in dev.read_jsonl(cohort)}
    qids, baseline, plans = dev.panel(label)
    verify = plans[:,:,dev.FULL_MENU.index((CAP,'verify'))]
    restart = plans[:,:,dev.FULL_MENU.index((CAP,'restart'))]
    indexes = {q:i for i,q in enumerate(qids)}
    observed, coordinates = [], []
    for p in sorted(dev.OUTPUT.glob(f'{label}-{CAP}-*.json')):
        data = json.loads(p.read_text())
        assert data['sha256'] == digest(dev.REG)
        for item in data['records']:
            if 'answer' not in item['answers']['verify']['branch']:
                assert item['answers']['verify'] == item['answers']['restart']
                continue
            q, seed = item['id'], item['seed']
            coordinates.append((indexes[q],seeds.index(seed)))
            observed.append(features(original[q,seed],tokenizer,router,choices[q]))
    assert len(coordinates) == len(set(coordinates))
    index = tuple(np.asarray(coordinates).T)
    difference = restart-verify
    tracked = np.zeros(verify.shape[:2],dtype=bool)
    tracked[index] = True
    assert np.all(difference[~tracked] == 0)
    return dict(label=label, questions=len(qids), seeds=seeds, index=index, base=baseline,
                verify=verify, delta=difference, x=np.asarray(observed), y=difference[index])


def regress(source, target):
    x = source['x']
    average, scale = x.mean(axis=0), np.maximum(x.std(axis=0),.15)
    design = (x-average)/scale
    mean = source['y'].mean(axis=0)
    coefficients = np.linalg.solve(design.T @ design+10*np.eye(x.shape[1]),design.T @ (source['y']-mean))
    return [(p['x']-average)/scale @ coefficients+mean for p in (source,target)]


def probability(values, price, temperature):
    logits = values[:,0]-price*values[:,1]/CAP
    if temperature == 0:
        return (logits >= 0).astype(float)
    return 1/(1+np.exp(-np.clip(logits/temperature,-50,50)))


def price_at_half_budget(values, temperature):
    tokens = values[:,1]
    budget = tokens.mean()/2
    low, high = -4096., 4096.
    for _ in range(64):
        price = (low+high)/2
        if np.mean(probability(values,price,temperature)*tokens) > budget:
            low = price
        else:
            high = price
    return min((low,high),key=lambda p:abs(np.mean(probability(values,p,temperature)*tokens)-budget))


def evaluate(target, risks):
    p = np.zeros(target['verify'].shape[:2])
    p[target['index']] = risks
    return target['verify']+p[:,:,None]*target['delta']


def comparison(matrices, results, target):
    count = target['questions']
    rng = np.random.default_rng(101939+count)
    ids = rng.integers(count,size=(10000,count))
    fixed = matrices['fixed_half']
    return {k:dict(**dev.projections.score(out,target['base']),
                   accuracy=float(out[:,:,0].mean()), generated_tokens=float(out[:,:,1].mean()),
                   expected_restart_share=float(results[k].mean()),
                   accuracy_delta_vs_fixed_half=float((out-fixed)[:,:,0].mean()),
                   delta_vs_fixed_half_ci95=np.quantile((out-fixed)[:,:,0].mean(axis=1)[ids].mean(axis=1),[.025,.975]).tolist(),
                   tokens_delta_vs_fixed_half=float((out-fixed)[:,:,1].mean()))
            for k,out in matrices.items()}


def fit_and_evaluate(source, target):
    train, predicted = regress(source,target)
    previous = len(target['x'])
    probabilities = {'verify':np.zeros(previous), 'restart':np.ones(previous), 'fixed_half':np.full(previous,.5)}
    prices = {}
    for temperature in TEMPERATURES:
        name = 'greedy_ridge' if temperature == 0 else f'softmax_{temperature}'
        prices[name] = price_at_half_budget(train,temperature)
        probabilities[name] = probability(predicted,prices[name],temperature)
    matrices = {k:evaluate(target,v) for k,v in probabilities.items()}
    delta = target['y'][:,0]
    decisive = delta != 0
    return dict(train=source['label'], test=target['label'], questions=target['questions'],
        capped_rescues=previous, decisive_pairs=int(decisive.sum()), prices=prices,
        seed_ids=target['seeds'],
        signed_accuracy_ranking=float((np.sign(predicted[decisive,0])==delta[decisive]).mean()),
        constant_ranking=float((np.sign(source['y'][:,0].mean())==delta[decisive]).mean()),
        out_of_panel_cost_delta_mae=float(np.abs(predicted[:,1]-target['y'][:,1]).mean()),
        constant_cost_delta_mae=float(np.abs(source['y'][:,1].mean()-target['y'][:,1]).mean()),
        results=comparison(matrices,probabilities,target))


def run():
    if not REG.exists():
        register()
    verify_inputs(REG,digest(REG))
    original = json.loads(held.REG.read_text())['original']
    router = FrozenQAdapter(original['path'],expected_sha256=original['sha256'])
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    first, second = (load(panel,tokenizer,router) for panel in dev.PANELS)
    results = [fit_and_evaluate(first,second),fit_and_evaluate(second,first)]
    evidence = dict(created=utc(), registration_sha256=digest(REG), panels=results)
    write(OUTPUT/'AUDIT.json',evidence)
    print(json.dumps(evidence,indent=2))


if __name__ == '__main__':
    run()
