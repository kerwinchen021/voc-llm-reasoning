"""Test the added decision value of arithmetic visible in a paid 64-token prefix."""
from collections import Counter
from fractions import Fraction
from pathlib import Path
import re
import sys

import numpy as np
from tokenizers import Tokenizer
from collect_sciq_word_reviews import bind, register
from fit_author_prefix_purchase import PRICES, SEEDS, bill, fit, load_matrix, predict, route
from fit_range_actions import sources
from freeze_margin_stop import report
from measure_capped_original_tail import source
from measure_prefix_calculation import study_dir
from measure_stop_release import LITERAL
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL, hash_file
from run_resume16_transfer import panels

N = r'(?<![\w.])[+-]?\d+(?:\.\d+)?'
EQUATION = re.compile(rf'({N})\s*([+*/×÷−-])\s*({N})\s*=\s*({N})(?![\w.])')
OPS = {'+':Fraction.__add__, '-':Fraction.__sub__, '−':Fraction.__sub__, '*':Fraction.__mul__,
       '×':Fraction.__mul__, '/':Fraction.__truediv__, '÷':Fraction.__truediv__}


def literals(text):
    values = []
    for token in LITERAL.findall(text):
        try:
            values.append(Fraction(token.replace(',', '')))
        except (ValueError, ZeroDivisionError):
            continue
    return values


def signals(text, question):
    stem = question.rsplit(' Answer choices are ', 1)[0]
    original = set(literals(stem))
    values = literals(text)
    menu = {Fraction(s.replace(',', '')) for s in options(question)}
    equalities = EQUATION.findall(text)
    result = []
    for left, op, right, stated in equalities:
        if op in ('/', '÷') and not Fraction(right):
            continue
        if OPS[op](Fraction(left),Fraction(right)) == Fraction(stated):
            result.append(Fraction(stated))
    return [len(values),len(set(values)),len(set(values)-original),len(set(values)&menu),
            bool(values and values[-1] in menu), text.count('='),len(equalities),len(result),
            len(set(result)&menu),len(re.findall(r'\b(?:divide|multiply|subtract|add|per|ratio|convert)\b',text.lower()))]


def evidence(root, tok):
    bank, refs = source(root)
    items = {'source':{}}
    def add(panel, q, control):
        state = control['original_state']
        assert control['problem_id']==q['id'] and state['question']==q['question']
        text = tok.decode(state['reasoning'][:64],skip_special_tokens=True)
        k = (q['id'],control['seed'])
        rec = items.setdefault(panel,{})
        assert k not in rec
        rec[k] = signals(text,q['question'])
    for f,h,field in refs.values():
        data = checked_batch(f,h)
        for c in (data['arms']['original'] if field=='arms' else data['arm'])['rows']:
            add('source',bank[c['problem_id']],c)
    for panel,qs,controls,_,_ in panels(root,bind(root)[0]).values():
        for q,c in zip(qs,controls,strict=True):
            add(panel,q,c)
    return items


def matched_random(early, original, buy, totals):
    # Permute the paired two-seed decision vectors together to keep counts and dependence.
    rng = np.random.default_rng(730221)
    kept = []
    for _ in range(20):
        ix = np.argsort(rng.random((500,buy.shape[1])),axis=1)
        picks = buy[:,ix]
        costs = np.einsum('sbn,snk->sbk',picks,original[:,:,1:]) + early.sum(axis=1)[:,None,1:]
        mask = np.all(np.abs(costs / totals[:,None,1:] - 1) <= .05,axis=(0,2))
        acc = np.einsum('sbn,sn->sb',picks,original[:,:,0]-early[:,:,0])+early[:,:,0].sum(axis=1)[:,None]
        kept.extend(acc[:,mask].T.tolist())
    return dict(draws=10000, within_five_percent=len(kept), mean_correct=np.mean(kept,axis=0).tolist() if kept else None)


def run(root):
    parent = study_dir(root)/'mixed-budget/extra-source/expression-adapter/science-prefix'
    a = parent/'author64'; out = a/'arithmetic';out.mkdir(exist_ok=True)
    file = MODEL.with_name('tokenizer.json')
    reg = register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)), tokenizer=hash_file(file),
        source=hash_file(a/'AUDIT.json'), transfer=hash_file(parent/'AUDIT.json'), prior=hash_file(a/'purchase/FROZEN.json'),
        scope='Append prespecified counts of arithmetic and numeric mentions in first 64 original tokens. Hold groups, current scores, price grid, fit, seeds and charges equal to prior author64. '
        'Leave each of five author forms out to select price by original rule. Freeze before scoring exposed development. Compare previous score-only decisions and 10k paired random permutations retaining costs within 5% in both seeds. No formally held data.'))
    items = evidence(root,Tokenizer.from_file(str(file)))
    ids,x,early,original = load_matrix(a)
    def append(panel, ids, x):
        extra=np.array([[items[panel][k,s] for k in ids] for s in SEEDS])
        return np.concatenate((x,extra),axis=2), np.count_nonzero(extra,axis=(0,1)).tolist()
    x,counts = append('source',ids,x)
    form={r['id']:r['form'] for r in sources(root)}
    forms=np.array([form[k] for k in ids])
    oof=np.empty((2,len(ids),2))
    for name in sorted(set(forms)):
        test=forms==name
        oof[:,test]=predict(fit(x[:,~test],early[:,~test],original[:,~test]),x[:,test])
    base=original.sum(axis=1);grid=[];best=None
    for price in [None,*PRICES]:
        buy=route(oof,price);totals=bill(early,original,buy).sum(axis=1)
        gains=totals[:,0]-base[:,0]
        key=(max(0,float((2*totals[:,1]/base[:,1]-1).max()),float((totals[:,2]/base[:,2]-1).max())),
             -int(gains.min()),-int(gains.sum()),int(totals[:,1].sum()))
        grid.append(dict(price=price,totals=totals.tolist(), purchases=buy.sum(axis=1).tolist()))
        if best is None or key<best[0]:best=(key,price)
    register(out/'FROZEN.json',dict(registration=reg,model=fit(x,early,original),price=best[1]))
    fixed=read(out/'FROZEN.json')
    results={}
    def evaluate(panel, predictions, early, original, counts):
        buy=route(predictions,fixed['price']); actual=bill(early,original,buy)
        results[panel]=dict(paired=report(actual,original),purchases=buy.sum(axis=1).tolist(),signal_counts=counts,
            random=matched_random(early,original,buy,actual.sum(axis=1)))
    evaluate('source',oof,early,original,counts)
    for panel in ('ARC-Challenge','ARC-Easy','SciQ'):
        ids,x,early,original=load_matrix(parent,panel)
        x,counts=append(panel,ids,x)
        evaluate(panel,predict(fixed['model'],x),early,original,counts)
    atomic(out/'AUDIT.json',dict(registration=reg,frozen=hash_file(out/'FROZEN.json'),seeds=SEEDS,source_grid=grid,results=results))
    print(fixed['price'],{k:(v['paired']['totals'],v['signal_counts'][6:9]) for k,v in results.items()})


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
