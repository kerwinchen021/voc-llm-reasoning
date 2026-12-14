"""Export fixed, label-free tensor inputs and MLX expectations for a device check."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from transformers import AutoTokenizer
from collect_sciq_word_reviews import register
from measure_prefix_calculation import study_dir
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,MODEL_SHA,hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy
from train_numeric_candidate_verifier import contexts


def run(root):
    ver=study_dir(root)/'mixed-budget/extra-source/expression-adapter/option-adapter/verifier'
    out=ver/'transport';out.mkdir(exist_ok=True)
    a=read(ver/'evaluation/AUDIT.json');fr=read(ver/'evaluation/FROZEN.json')
    probe={}
    for name,h in a['receipts'].items():
        if name.startswith('transfer175-'):
            f=ver/'evaluation'/name;assert hash_file(f)==h;probe.update(read(f)['rows'])
    selected=[]
    for is_high in (True,False):
        pool=[k for k,v in probe.items() if (v['margin']>=fr['cut'])==is_high]
        nearest=min(pool,key=lambda k:(abs(probe[k]['margin']-fr['cut']),k))
        other=min((k for k in pool if k!=nearest),key=lambda k:sha256(('verifier-transport/'+k).encode()).digest())
        selected.extend([nearest,other])
    bank={q['id']:q['question'] for q in map(json.loads,(legacy.ROOT/'cohort896.jsonl').read_text().splitlines())}
    tok=AutoTokenizer.from_pretrained(str(MODEL.parent),local_files_only=True);items={}
    for k in selected:
        q=bank[k];menu=options(q);seq=contexts(tok,q.rsplit(' Answer choices are ',1)[0],menu);r=probe[k]
        assert max(map(len,seq))*len(seq)==r['submitted']
        items[k]=dict(inputs=seq,menu=menu,mlx={f:r[f] for f in ('prob','choice','margin','submitted')})
    register(out/'FIXTURES.json',dict(source=hash_file(ver/'evaluation/AUDIT.json'),policy=hash_file(ver/'evaluation/FROZEN.json'),
        code=hash_file(Path(__file__)),runner=hash_file(root/'compare_verifier_devices.py'),base=MODEL_SHA,adapter=hash_file(ver/'adapter/adapters.safetensors'),
        config=hash_file(ver/'adapter/adapter_config.json'),yes_no=[tok.encode(x,add_special_tokens=False)[0] for x in ('Yes','No')],
        pad=tok.pad_token_id,cut=fr['cut'],rows=items,scope='Four exposed development items, deterministic closest and hashed example on each side of frozen 0.625 threshold. No gold. CPU is a transport check, CUDA requires a separate actual leased-device receipt. Report numerical drifts, answer agreement and threshold agreement.'))


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
