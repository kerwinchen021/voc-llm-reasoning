"""Build a private per-state replay from the three actually measured STOP-answer exits."""
from pathlib import Path
import json
import sys
from tokenizers import Tokenizer
from measure_stop_release import raw_rows,SEEDS,CAPS
from measure_prefix_calculation import study_dir
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file,MODEL
from stochastic_voc import mathqa_validation_extension_online as legacy


def run(root):
    p=study_dir(root);e=p/'mixed-budget/extra-source/expression-adapter';out=e/'stop-release'
    a=read(out/'AUDIT.json');cfg=read(out/'FROZEN.json')['config'];assert tuple(cfg)==(192,'terminal')
    bank={q['id']:q for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    tok=Tokenizer.from_file(str(MODEL.with_name('tokenizer.json')));entries=[]
    for panel,h in a['panels'].items():
        f=out/(panel.upper()+'.json');assert hash_file(f)==h;d=read(f);keys={}
        for n,digest in d['receipts'].items():
            f=out/n;assert hash_file(f)==digest;s=int(f.stem.split('-')[1])
            for k,v in read(f)['rows'].items():keys[k,s]=v
        raw=raw_rows({k for k,s in keys})
        for (k,s),probes in sorted(keys.items()):
            v=raw[k,s];q=bank[k];answer=v['raw']['answer'];opts=q['question'].rsplit(' Answer choices are ',1)[1].removesuffix('. Give the numerical value.').split(', ')
            events=[]
            for c in CAPS:
                text=tok.decode(answer['token_ids'][:c],skip_special_tokens=True);z=probes[str(c)];ev=z['evidence'] or {}
                events.append(dict(cap=c,consumed=min(len(answer['token_ids']),c),text=text,metric=z['early'],phase=z['phase'],margin=z['margin'],
                    choice=None if z['choice'] is None else opts[z['choice']],mentioned=None if 'choice' not in ev else opts[ev['choice']],cue=bool(ev.get('recent') and ev.get('terminal'))))
            entries.append(dict(id=k,seed=s,panel=panel,question=q['question'],answer=q['answer'],original=answer['text'],base=[v['correct'],v['output_tokens'],v['output_tokens']+v['input_tokens_submitted']],events=events))
    dest=root.parents[1]/'research-site-handoff/voc/assets/replays/stop-release';dest.mkdir(exist_ok=True)
    blob=json.dumps(entries,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    (dest/'index.html').write_text((root/'stop_release_template.html').read_text().replace('<!-- source records -->','<script type="application/json" id="records">'+blob+'</script>'))
    print(len(entries),hash_file(dest/'index.html'))


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
