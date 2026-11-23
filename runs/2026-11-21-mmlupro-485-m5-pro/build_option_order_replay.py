"""Publish matched author-pilot option orders and verifier reads from hashed receipts."""
import json
from pathlib import Path
import sys
from zipfile import ZipFile
import freeze_abstention_budget as old
from measure_prefix_calculation import study_dir
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from train_rotated_option_adapter import permutation


def audited_rows(path,audit,prefix):
    rows={}
    for name,h in audit['receipts'].items():
        if name.startswith(prefix):
            f=path/name;assert hash_file(f)==h;batch=read(f)['rows']
            assert set(batch).isdisjoint(rows);rows.update(batch)
    return rows


def run(root):
    a=study_dir(root)/'mixed-budget/extra-source/expression-adapter/option-adapter'
    letters=a/'evaluation';ver=a/'verifier/evaluation'
    l,v=read(letters/'AUDIT.json'),read(ver/'AUDIT.json')
    stages={}
    for model in ('base','adapted'):
        stages[model]=(audited_rows(letters,l,'author-'+model+'-'),audited_rows(ver,v,'pilot-'+model+'-'))
    with ZipFile(old.MATHQA) as z:author=json.loads(z.read('train.json'))
    cases=[]
    for k in read(letters/'REGISTRATION.json')['author_validation']:
        q=author[int(k)];menu=old.numeric_options(q['options']);values=[z[0] for z in menu.values()]
        row=dict(id=k,question=q['Problem'],menu=values,gold=list(menu).index(q['correct'].strip().lower()),
                 orders=[permutation(k,0),permutation(k,2)],models={})
        for name,(lrows,vrows) in stages.items():
            lr=lrows[k];vr=vrows[k]
            row['models'][name]=dict(choices=lr['views'],letters_input=lr['submitted'],choice=vr['choice'],
                probabilities=vr['prob'],verifier_input=vr['submitted'])
        cases.append(row)
    assert len(cases)==160 and all(len(z)==160 for pair in stages.values() for z in pair)
    template=Path(__file__).with_name('option_order_template.html').read_text()
    payload=json.dumps(cases,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    site=root.parents[1]/'research-site-handoff/voc/assets/replays/option-order';site.mkdir(parents=True,exist_ok=True)
    (site/'index.html').write_text(template.replace('@@DATA@@',payload))
    print(len(cases),hash_file(site/'index.html'))


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
