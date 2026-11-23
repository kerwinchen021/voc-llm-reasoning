"""Generate a private, self-contained replay using only checked development-transfer receipts."""
import json
from pathlib import Path
import sys
from portable_voc import hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy


def read(p):
    return json.loads(p.read_text())


def run(root):
    e,=(f.parent for f in root.rglob('expression-adapter/TRAINED.json'))
    out=e/'reserved-transfer';audit=read(out/'AUDIT.json');reg=read(out/'FROZEN.json');assert hash_file(out/'FROZEN.json')==audit['frozen']
    ids=reg['hard']+reg['cheap'];roster={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    detail={k:dict(id=k,question=roster[k]['question'],answer=roster[k]['answer'],seeds={}) for k in ids};refs={}
    for name,h in read(legacy.OUTPUT/'AUDIT.json')['batch_hashes'].items():
        f=Path(name);assert hash_file(f)==h;d=read(f)
        for v in d['arms']['original70']['rows']:
            if v['problem_id'] in detail:refs[v['problem_id'],v['seed']]=(v['raw'].get('answer') or {}).get('text','')
    for name,h in audit['receipts'].items():
        f=out/name;assert hash_file(f)==h;s=int(f.stem.split('-')[0])
        for k,v in read(f)['rows'].items():
            row=dict(v);raw=row.pop('raw',{});obs=raw.get('read');row.update(originalText=refs[k,s],phase=raw.get('phase'),scores=obs['scores'] if obs else [])
            detail[k]['seeds'][s]=row
    assert all(len(v['seeds'])==2 for v in detail.values())
    for j,s in enumerate(audit['seeds']):
        for key,field in [('totals','candidate'),('reference','original')]:
            assert [sum(v['seeds'][s][field][i] for v in detail.values()) for i in range(3)]==audit['scopes']['combined'][key][j]
    dst=root.parents[1]/'research-site-handoff/voc/assets/replays/reserved-numeric';dst.mkdir(exist_ok=True)
    template=(root/'reserved_numeric_template.html').read_text();blob=json.dumps(list(detail.values()),ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    (dst/'index.html').write_text(template.replace('<!-- records -->','<script id="data" type="application/json">'+blob+'</script>'))
    print(len(detail),hash_file(dst/'index.html'))


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
