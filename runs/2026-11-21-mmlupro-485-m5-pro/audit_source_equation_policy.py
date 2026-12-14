"""Learn verified arithmetic formula classes on the author train split, then price abstention."""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from tokenizers import Tokenizer

import freeze_abstention_budget as train
from audit_archived_prefix_allocation import groups
from collect_sciq_word_reviews import register
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL, hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy


def body_features(body):
    return sorted(train.program.terms(body))


def propose(learner, vectorizer, body, options):
    scores = learner.decision_function(vectorizer.transform([body]))[0]
    mass = np.exp((scores - scores.max()) / .25)
    mass /= mass.sum()
    values = list(map(Fraction, options))
    votes = np.zeros(len(options))
    numbers = train.program.quantities(body)
    for code, weight in zip(learner.classes_, mass, strict=True):
        try:
            result = train.program.execute(code, numbers)
        except (ValueError, IndexError, ZeroDivisionError, OverflowError):
            continue
        if result in values:
            votes[values.index(result)] += weight
    top = int(np.argmax(votes))
    confidence = float(np.sort(votes)[-1] - np.sort(votes)[-2])
    return top, confidence


def run(root):
    src = study_dir(root)
    out = src / 'formula-classes'
    out.mkdir(exist_ok=True)
    ids = read(src / 'REGISTRATION.json')['training']
    seeds = read(src / 'REGISTRATION.json')['seeds']
    reg = register(out / 'REGISTRATION.json', dict(
        code=hash_file(Path(__file__)), source=hash_file(src / 'AUDIT.json'),
        author=train.MATHQA_SHA, price='threshold on other four folds, 48% generated and 100% total',
        scope='Source development only. Train an L2 one-vs-rest linear SVM on masked word ngrams and verified formula labels from the prior protected author train bank. Remove signatures and trigram near duplicates of all 896 archived prompts. Formula frequency >=3, C=2; softmax temperature .25; sum probability of exact menu results, confidence is top-two mass gap including invalid formula mass in denominator. No target formula used. Only query the 256 source states. Compare program then full Original70, and program then native cap96. Charge tokenized query even when skipping the formula, exact output length if used. Report actual CPU component times; archived LM replay. Keep transfer and formal readouts sealed.'))
    assert hash_file(train.MATHQA) == train.MATHQA_SHA
    with ZipFile(train.MATHQA) as z:
        author = json.loads(z.read('train.json'))
    data = {q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    gram = train.SOURCE.overlap.trigrams
    signature = train.program.source.exposure.signature
    stems = [train.stem(q['question']) for q in data.values()]
    forbidden = set(map(signature, stems))
    bank = [i for i in read(src.parent.parent/'FROZEN.json')['program_bank_ids']
            if signature(author[i]['Problem']) not in forbidden]
    near = train.SOURCE.overlap.nearest({i:gram(q) for i,q in enumerate(stems)},
                                        {i:gram(author[i]['Problem']) for i in bank})
    bank = [i for i in bank if near[i][1] < .85]
    assert len(bank) == read(src.parent/'AUDIT.json')['bank_size']
    counts = Counter(author[i]['linear_formula'].strip() for i in bank)
    used = [i for i in bank if counts[author[i]['linear_formula'].strip()] >= 3]
    tick = perf_counter()
    vectorizer = TfidfVectorizer(analyzer=body_features, min_df=2, sublinear_tf=True)
    x = vectorizer.fit_transform(author[i]['Problem'] for i in used)
    learner = LinearSVC(C=2., dual=True, max_iter=10000, random_state=937).fit(
        x, [author[i]['linear_formula'].strip() for i in used])
    fit_time = perf_counter() - tick
    fingerprint = sha256(learner.coef_.tobytes() + learner.intercept_.tobytes() +
                         json.dumps([learner.classes_.tolist(),vectorizer.get_feature_names_out().tolist()]).encode()
                         + vectorizer.idf_.tobytes()).hexdigest()
    tokenizer = Tokenizer.from_file(str(MODEL.with_name('tokenizer.json')))
    def length(t):
        return len(tokenizer.encode(t,add_special_tokens=False).ids)
    detail = {}
    ref = np.zeros((2,len(ids),3),dtype=int)
    short = np.zeros_like(ref)
    original_receipts = read(src/'AUDIT.json')['receipts']
    small_receipts = read(src/'native-tail/AUDIT.json')['receipts']
    query = []
    immediate = []
    confidence = []
    for i,k in enumerate(ids):
        row = data[k]
        stem, menu = row['question'].rsplit(' Answer choices are ',1)
        options = menu.removesuffix('. Give the numerical value.').split(', ')
        tick = perf_counter()
        choice, margin = propose(learner,vectorizer,stem,options)
        elapsed = perf_counter()-tick
        emitted = length(r'\boxed{'+options[choice]+'}')
        query.append(length(row['question']))
        hit = int(Fraction(options[choice])==Fraction(row['answer']))
        immediate.append([hit, emitted, query[-1]+emitted])
        confidence.append(margin)
        detail[k] = dict(choice=choice,confidence=margin,seconds=elapsed)
    for j,seed in enumerate(seeds):
        for start in range(0,len(ids),8):
            name = f'{start//8:02d}-{seed}.json'
            raw, capped = src/name, src/'native-tail'/name
            assert hash_file(raw)==original_receipts[name] and hash_file(capped)==small_receipts[name]
            rows, small = read(raw)['rows'],read(capped)['rows']
            for i,k in enumerate(ids[start:start+8],start):
                v = small[k]['96']
                from voc_baseline.grading import grade_answer
                hit = int(grade_answer(v['text'],data[k]['answer'],data[k]['grader']).correct)
                ref[j,i] = rows[k]['original']
                short[j,i] = [hit,v['gen'],v['total']]
    _, fold = groups(ids,data)
    margin = np.array(confidence)
    answer = np.array(immediate)
    reports = {}
    for name, fallback in [('original',ref),('native96',short)]:
        paid = fallback.copy()
        paid[:,:,2] += query
        realized = paid.copy()
        takes = np.zeros(len(ids),bool)
        thresholds = []
        for f in range(5):
            tr,te = fold!=f,fold==f
            baseline = ref[:,tr].sum(axis=1)
            best = None
            for cut in np.r_[np.inf,np.unique(margin[tr & (margin>0)])]:
                mask = margin>=cut
                trial = np.where(mask[None,:,None],answer[None],paid)[:,tr].sum(axis=1)
                excess = max(0.,max(trial[:,1]/(.48*baseline[:,1]))-1,max(trial[:,2]/baseline[:,2])-1)
                key = (excess,-min(trial[:,0]-baseline[:,0]),-sum(trial[:,0]),sum(trial[:,1]))
                if best is None or key < best[0]:
                    best = key,cut
            cut = best[1]
            use = te & (margin>=cut)
            takes |= use
            realized[:,use] = answer[use]
            thresholds.append(float(cut) if np.isfinite(cut) else None)
        totals = realized.sum(axis=1)
        base = ref.sum(axis=1)
        reports[name] = dict(totals=totals.tolist(),adopted=int(takes.sum()),
                             correct_adopted=int(answer[takes,0].sum()),cuts=thresholds,
                             passes=bool(np.all(totals[:,0]>base[:,0]) and
                                         np.all(2*totals[:,1]<=base[:,1]) and np.all(totals[:,2]<=base[:,2])))
    atomic(out/'SOURCE.json',dict(registration=reg,model_hash=fingerprint,author_train=len(used),
          bank_hash=sha256(json.dumps(used).encode()).hexdigest(),classes=len(learner.classes_),
          feature_count=x.shape[1],fit_seconds=fit_time,reference=ref.sum(axis=1).tolist(),
          original96=short.sum(axis=1).tolist(),seeds=seeds,results=reports,rows=detail))
    print(reports,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve())
