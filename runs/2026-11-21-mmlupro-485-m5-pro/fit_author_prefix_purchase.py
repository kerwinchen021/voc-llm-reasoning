"""Learn the net value of buying Original70 after a paid 64-token numerical read."""
from pathlib import Path
import sys
import numpy as np
from sklearn.linear_model import Ridge
from collect_sciq_word_reviews import register
from fit_range_actions import sources
from freeze_margin_stop import report
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file

SEEDS = (103303, 103307)
PRICES = (0., .1, .25, .5, 1., 2., 4., 8.)


def features(scores, prior, early):
    raw = np.array(scores)
    neutral = np.array(prior)
    adjusted = raw - 0.5 * neutral
    best = int(adjusted.argmax())
    top = np.sort(adjusted)[::-1]
    return [top[0], top[0]-top[1], top[0]-top[-1], raw.std(), neutral.std(),
            int(raw.argmax()==best), int(neutral.argmax()==best), early[1], early[2]-early[1]]


def load_matrix(directory, panel=None):
    audit = read(directory/'AUDIT.json')
    rows = {}
    for name, digest in audit['receipts'].items():
        if panel and not name.startswith(panel+'-'):
            continue
        p = directory/name
        assert hash_file(p) == digest
        batch = read(p)
        seed = int(p.stem.split('-')[-1]) if panel else batch['seed']
        for key, row in batch['rows'].items():
            if panel:
                at = row['caps']['64']
                value = at['metrics']['0.5']['vector']
                scores = at['scores']
            else:
                value, scores = row['early'], row['scores']
            assert (key, seed) not in rows
            rows[key, seed] = (features(scores, row['prior'], value), value, row['original'])
    ids = sorted({k for k, s in rows})
    assert len(rows) == len(ids)*2
    arrays = [np.array([[rows[k,s][i] for k in ids] for s in SEEDS]) for i in range(3)]
    return ids, *arrays


def fit(x, early, original):
    y = original[:,:,[0,1]].astype(float)
    y[:,:,0] -= early[:,:,0]
    y[:,:,1] /= 1024
    mean = x.mean(axis=(0,1))
    scale = x.std(axis=(0,1))
    scale[scale < 1e-6] = 1
    z = (x-mean)/scale
    models = []
    for head in range(5):
        picks = np.random.default_rng(73171+head).integers(x.shape[1],size=x.shape[1])
        m = Ridge(alpha=24).fit(z[:,picks].reshape(-1,z.shape[-1]), y[:,picks].reshape(-1,2))
        models.append(dict(coef=m.coef_.tolist(), bias=m.intercept_.tolist()))
    return dict(mean=mean.tolist(), scale=scale.tolist(), heads=models)


def predict(frozen, x):
    z = (x-np.array(frozen['mean']))/np.array(frozen['scale'])
    return np.mean([z@np.array(m['coef']).T + m['bias'] for m in frozen['heads']],axis=0)


def route(y, price):
    if price is None:
        return np.zeros(y.shape[:2],dtype=bool)
    return y[:,:,0] > price*np.maximum(0,y[:,:,1])


def bill(early, original, buy):
    actual = early.copy()
    actual[:,:,0] = np.where(buy, original[:,:,0], early[:,:,0])
    actual[:,:,1:] += original[:,:,1:]*buy[:,:,None]
    return actual


def run(root):
    parent = study_dir(root)/'mixed-budget/extra-source/expression-adapter/science-prefix'
    source = parent/'author64'
    out = source/'purchase'
    out.mkdir(exist_ok=True)
    reg = register(out/'REGISTRATION.json', dict(code=hash_file(Path(__file__)),
        training=hash_file(source/'AUDIT.json'), development=hash_file(parent/'AUDIT.json'), seeds=SEEDS,
        prices=[None,*PRICES], alpha=24, scope='Fit five question-bootstrap ridge heads for gain in correctness and cost of repurchasing Original70 from scratch, from paid 64-token conditional numerical scores. '
        'Leave each author source form out to choose price. Optimize violations of half generation and total at most Original70, then worst accuracy gain, then sum correct and generation. '
        'Include fixed exit as a candidate. Freeze on 47 measured author questions only. Exposed science development and both formal and independent sets excluded from fit and price choice. '
        'Report held-form tuning estimate, all three exposed science groups, direct exit and purchase counts. No whole-policy timing.'))
    ids,x,early,original = load_matrix(source)
    group = {r['id']:r['form'] for r in sources(root)}
    forms = np.array([group[k] for k in ids])
    oof = np.empty((2,len(ids),2))
    for form in sorted(set(forms)):
        left = forms==form
        m = fit(x[:,~left],early[:,~left],original[:,~left])
        oof[:,left] = predict(m,x[:,left])
    best = None
    grid = []
    base = original.sum(axis=1)
    for price in [None,*PRICES]:
        buy = route(oof, price)
        sums = bill(early, original, buy).sum(axis=1)
        gain = sums[:,0]-base[:,0]
        key = (max(0,float((2*sums[:,1]/base[:,1]-1).max()),float((sums[:,2]/base[:,2]-1).max())),
               -int(gain.min()),-int(gain.sum()),int(sums[:,1].sum()))
        grid.append(dict(price=price, buys=buy.sum(axis=1).tolist(), totals=sums.tolist()))
        if best is None or key<best[0]: best = (key,price)
    model = fit(x,early,original)
    register(out/'FROZEN.json', dict(registration=reg,model=model, price=best[1]))
    fixed = read(out/'FROZEN.json')
    results = {}
    def evaluate(y,early,original):
        buy = route(y,fixed['price'])
        return dict(purchases=buy.sum(axis=1).tolist(), paired=report(bill(early,original,buy),original),
                    fixed64=early.sum(axis=1).tolist())
    results['source_held_form'] = evaluate(oof, early, original)
    for panel in ('SciQ','ARC-Challenge','ARC-Easy'):
        keys,x,early,original = load_matrix(parent,panel)
        assert set(keys).isdisjoint(ids)
        results[panel] = evaluate(predict(fixed['model'],x),early,original)
    atomic(out/'AUDIT.json', dict(registration=reg, frozen=hash_file(out/'FROZEN.json'), forms=sorted(set(forms)), grid=grid, results=results))
    print(fixed['price'], {k:v['paired']['totals'] for k,v in results.items()})


if __name__ == '__main__':
    run(Path(sys.argv[1]).resolve())
