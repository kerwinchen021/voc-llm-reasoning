"""Bound savings possible from changing only Original70's last answer decode."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_resume16_transfer import panels
from stage_range_training import ROOT


def run(root):
    src=root/ROOT/"sciq";word=src/"word-numbers";out=root/ROOT/"range-training-mixed"
    groups=defaultdict(lambda:defaultdict(Counter));hashes={}
    def add(group,name,rows,h):
        seed=Path(name).stem.split("-")[-1]
        tic=groups[group][seed];hashes[group+"/"+name]=h
        for r in rows:
            answered=(r["raw"].get("answer") or {}).get("token_ids",[])
            g=r["output_tokens"];initial=len(r["original_state"]["reasoning"])
            assert initial<=g and len(answered)<=g and r["seed"]==int(seed)
            tic.update(n=1,full=g,initial=initial,answer=len(answered),other=g-len(answered),input=r["input_tokens_submitted"])
    for n,(panel,_,rows,_,h) in panels(root,word).items():add(panel,n,rows,h)
    for n,h in read(src/"paired/AUDIT.json")["receipts"].items():
        if n.startswith("pilot/"):
            v=checked_batch(src/n,h)["arms"]["original"]
            add("SciQ training pilot",Path(n).name,v["rows"],h)
    for group in groups.values():
        for v in group.values():
            v["saving_ceiling_final_only_pct"]=100*v["answer"]/v["full"]
            v["entire_prefix_share_pct"]=100*v["initial"]/v["full"]
    result=dict(scope="Optimistic bound: erase every token of the last recorded answer and charge zero for any replacement. All other original paid tokens retained. No accuracy claim. Non-answer work includes native reasoning and interventions. No unseen formal examples used.",runner=hash_file(Path(__file__)),receipts=hashes,by_panel=groups)
    atomic(out/"ORIGINAL_FLOOR.json",result)
    for k,ss in groups.items():print(k,[(v["n"],round(v["saving_ceiling_final_only_pct"],1),round(v["entire_prefix_share_pct"],1)) for v in ss.values()])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
