"""Reconstruct frozen retrieval-448 from verified receipts and publish a local development replay."""
import collections
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def rows(folder, receipts, include=lambda name: True):
    result = {}
    for name, expected in receipts.items():
        if not include(name):
            continue
        path = folder / name
        assert sha(path) == expected, name
        for key, item in read(path)['rows'].items():
            assert key not in result
            result[key] = item
    return result


def run(root):
    e, = (p.parent for p in root.rglob('expression-adapter/TRAINED.json'))
    mix = e.parent.parent
    site = root.parents[1] / 'research-site-handoff/voc/assets/replays'
    frozen = read(e/'extended/FROZEN.json')
    assert frozen['choice'] == 'retrieval-448'
    old = json.loads((site/'mixed-budget/index.html').read_text().split('<script type="application/json" id="data">')[1].split('</script>')[0])
    assert old['receipt'] == sha(mix/'margin/SOURCE.json')
    reports = read(e/'AUDIT.json')['panels']
    executable = rows(e/'executable', read(e/'executable/TRANSFER.json')['receipts'])
    samples = read(e/'replicates/AUDIT.json')['receipts']
    threshold = read(e/'executable/FROZEN.json')['threshold']
    seeds = [101971,101977]
    counters = {}
    for s in seeds:
        attempts = [rows(e/'transfer/adapted', reports['transfer']['receipts'], lambda n:n.endswith(f'-{s}.json'))]
        for j in (1,2):
            attempts.append(rows(e/'replicates', samples,lambda n:n.startswith(f'transfer-{j}-') and n.endswith(f'-{s}.json')))
        for q in old['items']:
            k=q['id']; r=q['seeds'][str(s)]; native=r['caps']['448']; ref=r['original']
            top=None
            if not q['trusted']:
                tr=executable[k]; top=max(tr['candidates'],key=lambda x:x['similarity'],default=None)
            if top and top['similarity']>=threshold:
                options=q['question'].rsplit(' Answer choices are ',1)[1].removesuffix('. Give the numerical value.').split(', ')
                index=top['index'];g=top['length']+tr['emit'][index]
                current=[int(Fraction(options[index])==Fraction(q['answer'])),g,g+2*tr['query']]
                route='retrieval';output=top['trace']+' = '+options[index]
            else:
                route='trusted' if q['trusted'] else 'native'
                current=native['value'].copy()
                if not q['trusted']:current[2]+=tr['query']
                output=native['output']
            bucket=counters.setdefault(str(s),{}).setdefault(route,collections.Counter())
            for field,val in zip(('n','wins','losses','correct','original','gen','total'),(1,int(current[0]>ref[0]),int(current[0]<ref[0]),current[0],ref[0],*current[1:]),strict=True):bucket[field]+=val
            q['seeds'][str(s)]=dict(route=route,actual=current,original=ref,originalText=r['output'],output=output,
                samples=[] if q['trusted'] else [dict(text=a[k]['text'],match=a[k]['choice'] is not None,value=a[k]['value'],gen=len(a[k]['tokens']),submitted=a[k]['submitted']) for a in attempts])
        sums=[sum(v[f] for v in counters[str(s)].values()) for f in ('correct','gen','total')]
        assert sums==read(e/'extended/TRANSFER.json')['grid']['retrieval-448']['result']['totals'][seeds.index(s)]
    report=dict(frozen=sha(e/'extended/FROZEN.json'),choice=frozen['choice'],scope='351 previously exposed development questions, paired by question and seed. Token equivalents include CPU lookup and emission. Alternatives shown separately. Whole-policy wall unavailable.',seeds=counters)
    (e/'extended/ROUTES.json').write_text(json.dumps(report,indent=2)+'\n')
    dst=site/'expression';dst.mkdir(exist_ok=True)
    payload=json.dumps(old['items'],ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    template=(root/'expression_replay_template.html').read_text()
    (dst/'index.html').write_text(template.replace('<!-- actual records -->','<script id="records" type="application/json">'+payload+'</script>'))
    print(json.dumps(counters))


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve())
