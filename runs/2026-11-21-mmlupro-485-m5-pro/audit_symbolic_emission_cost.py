"""Reconstruct each trusted answer's single canonical emission and compare the old ledger."""
from pathlib import Path
from fractions import Fraction
import sys
from tokenizers import Tokenizer
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy
from measure_prefix_calculation import study_dir


def run(root):
    p=study_dir(root);mix=p/'mixed-budget';extra=mix/'extra-source';e=extra/'expression-adapter'
    choices=read(e/'prior/action/AUDIT.json');idx=choices['configs'].index([512,448])
    tokenizer=Tokenizer.from_file(str(MODEL.with_name('tokenizer.json')))
    sizes=lambda text:len(tokenizer.encode(text,add_special_tokens=False).ids)
    old=read(legacy.OUTPUT/'AUDIT.json');routes=read(legacy.ROOT/'PROGRAM_DECISIONS.json')['programs'];data={}
    for name,ids in [('source',read(extra/'REGISTRATION.json')['trusted']),('transfer',read(mix/'REGISTRATION.json')['cheap'])]:
        roster=set(ids);fix={};seeds=choices['seeds']
        for file,h in old['batch_hashes'].items():
            f=Path(file);assert hash_file(f)==h
            for row in read(f)['arms']['candidate']['rows']:
                k=row['problem_id']
                if k not in roster:continue
                val=routes[k][1];actual=r'\boxed{'+val+'}';assert actual==row['prediction'] and routes[k][0]==row['route']
                g=sizes(actual);over=sizes(r'\boxed{'+actual+'}')-g
                assert over>=0;fix[k]=[g,over]
        assert set(fix)==roster;over=sum(v[1] for v in fix.values());final={}
        for label,totals in [('retrieval448',read(e/'extended'/(name.upper()+'.json'))['grid']['retrieval-448']['result']['totals']),('calibrated_action',choices['panels'][name]['grid'][idx]['totals'])]:
            final[label]=[[v[0],v[1]-over,v[2]-over] for v in totals]
        data[name]=dict(n=len(ids),overcharge_per_seed=over,rows=fix,corrected=final)
    atomic(e/'EMISSION_AUDIT.json',dict(panels=data,seeds=seeds,source=hash_file(e/'prior/action/AUDIT.json'),scope='Historical mixed panels wrapped an already boxed archived trusted answer for tokenization. Score used original text and is unaffected. Single canonical box matches actual deployment. Original70, native reads and lexical outputs are unaffected. Preserve original ledgers with this correction alongside.'))
    print({k:[v['overcharge_per_seed'],v['corrected']] for k,v in data.items()})


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
