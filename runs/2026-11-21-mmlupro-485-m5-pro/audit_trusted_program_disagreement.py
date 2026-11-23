"""Test whether other frozen train-only equation solvers can repair the accepted symbolic branch."""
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
from audit_source_equation_policy import body_features,propose
from collect_sciq_word_reviews import register
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy


def run(root):
    p=study_dir(root);mix=p/'mixed-budget';extra=mix/'extra-source';out=extra/'trusted-review';out.mkdir(exist_ok=True)
    pre=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),classifier=hash_file(p/'formula-classes/SOURCE.json'),
        panel_a=hash_file(extra/'REGISTRATION.json'),panel_b=hash_file(mix/'REGISTRATION.json'),
        scope='Only the 73 and 95 original trusted-source items, disjoint development families. Compare existing/expanded symbolic reply to previous disjoint author-train formula classifier and prior de-duplicated verified-program retrieval. Test a fixed agreement override (both output same distinct value) and a stronger historical retrieval-threshold version. Count all disagreements, possible repairs including hindsight union on errors; charge two extra tokenized CPU queries on all trusted items and changed output length. No large-model calls and no reserved outcomes.'))
    data={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    routes=read(legacy.ROOT/'PROGRAM_DECISIONS.json')['programs']
    with ZipFile(train.MATHQA) as z:author=json.loads(z.read('train.json'))
    assert hash_file(train.MATHQA)==train.MATHQA_SHA
    stems=[train.stem(q['question']) for q in data.values()];sig=train.program.source.exposure.signature
    gram=train.SOURCE.overlap.trigrams;blocked=set(map(sig,stems))
    source=[i for i in read(p.parent.parent/'FROZEN.json')['program_bank_ids'] if sig(author[i]['Problem']) not in blocked]
    near=train.SOURCE.overlap.nearest({i:gram(q) for i,q in enumerate(stems)},{i:gram(author[i]['Problem']) for i in source})
    source=[i for i in source if near[i][1]<.85];bank,index=train.bank_index(author,source)
    counts=Counter(author[i]['linear_formula'].strip() for i in source)
    used=[i for i in source if counts[author[i]['linear_formula'].strip()]>=3]
    vec=TfidfVectorizer(analyzer=body_features,min_df=2,sublinear_tf=True)
    z=vec.fit_transform(author[i]['Problem'] for i in used)
    learner=LinearSVC(C=2.,dual=True,max_iter=10000,random_state=937).fit(z,[author[i]['linear_formula'].strip() for i in used])
    fingerprint=sha256(learner.coef_.tobytes()+learner.intercept_.tobytes()+
        json.dumps([learner.classes_.tolist(),vec.get_feature_names_out().tolist()]).encode()+vec.idf_.tobytes()).hexdigest()
    assert fingerprint==read(p/'formula-classes/SOURCE.json')['model_hash']
    tok=Tokenizer.from_file(str(MODEL.with_name('tokenizer.json')))
    def length(t):return len(tok.encode(t,add_special_tokens=False).ids)
    panels={'additional73':read(extra/'REGISTRATION.json')['trusted'],'prior95':read(mix/'REGISTRATION.json')['cheap']}
    info={};cases={}
    for panel,keys in panels.items():
        cnt=Counter();clock=0.;detail={}
        for k in keys:
            q=data[k];rule,old_text=routes[k];assert rule in ('existing','expanded')
            old=Fraction(str(old_text));gold=Fraction(q['answer'])
            stem,menu=q['question'].rsplit(' Answer choices are ',1)
            opts=menu.removesuffix('. Give the numerical value.').split(', ');tick=perf_counter()
            ans,score=propose(learner,vec,stem,opts)
            numeric=Fraction(opts[ans]) if score>0 else None
            lex,similarity,consensus,votes=train.program.propose(q['question'],bank,index)
            clock+=perf_counter()-tick
            override=numeric is not None and numeric==lex and numeric!=old
            strict=override and train.confirm.accepted(lex,similarity,consensus)
            cnt['questions']+=1;cnt['original_correct']+=old==gold
            cnt['union_possible_repairs']+=old!=gold and gold in (lex,numeric)
            cnt['retrieval_possible_repairs']+=old!=gold and gold==lex
            cnt['classifier_possible_repairs']+=old!=gold and gold==numeric
            cnt['extra_query_tokens']+=2*length(q['question'])
            for prefix,changed in [('agreement',override),('strict',strict)]:
                candidate=numeric if changed else old
                cnt[prefix+'_changes']+=changed;cnt[prefix+'_correct']+=candidate==gold
                cnt[prefix+'_wins']+=candidate==gold and old!=gold;cnt[prefix+'_losses']+=candidate!=gold and old==gold
                if changed:cnt[prefix+'_generated_delta']+=length(r'\boxed{'+opts[ans]+'}')-length(r'\boxed{'+str(old_text)+'}')
            detail[k]=dict(original=str(old),retrieval=str(lex) if lex is not None else None,
                classifier=str(numeric) if numeric is not None else None,margin=score,agreement=bool(override),strict=bool(strict))
        info[panel]=dict(counts=dict(cnt),cpu_seconds=clock);cases[panel]=detail
    atomic(out/'SOURCE.json',dict(registration=pre,source_only=True,solver_hash=fingerprint,panels=info,rows=cases))
    print(info)


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
