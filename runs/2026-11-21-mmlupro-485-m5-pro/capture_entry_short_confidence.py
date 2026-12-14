"""Retain already-computed margins on exposed entry short answers; check exact billing."""
from collections import Counter, defaultdict
import fcntl
from pathlib import Path
import sys

from mathbench_choice_readout import load_score_module
from mmlupro_blind_option_vectors import atomic
from mmlupro_bounded_correction import proposal
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_prompt_native_live import blind
from mmlupro_route_confirmation import REG, options
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
import portable_voc


class Capture:
    def __init__(self,backend):
        self.backend=backend
        self.draws=[]

    def __getattr__(self,key):
        return getattr(self.backend,key)

    def generate_to_box(self,requests,**kwargs):
        result=self.backend.generate_to_box(requests,**kwargs)
        self.draws.extend(result)
        return result


def run(root,model):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    src=root/"mmlu-author-dev-blind-fusion-replication"
    audit=read(src/"metal"/"RECONCILED.json")
    manifest=read(src/"metal"/"manifest.json")
    assert audit["receipts"]==manifest["receipts"] and audit["complete"] and audit["seeds_with_bill_mismatch"]==0
    _,plan,_,_,binding=inputs(root,model);assert binding["files"]==manifest["binding"]["files"]
    backend,_,_=v60.gate.backend_for(REG,plan)
    parent=root/"mmlupro-prompt-batch-independent-fresh"
    scorer=load_score_module(parent/read(parent/"REGISTRATION.json")["scorer"])
    data,_=load_problems(DataConfig(source="jsonl",split="train",partition="all",limit=None,path=str(src/"cohort.jsonl")))
    bank={p.id:p for p in data}
    path=root/"mmlu-author-dev-entry-native-transfer"
    counts=defaultdict(Counter); records={};sources={}
    with (path/"confidence.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name,digest in sorted(audit["receipts"].items()):
            block=checked_batch(src/"metal"/"batches"/name,digest)
            base=block["arms"]["fusion112"]
            rows=[row for row in base["rows"] if row["executed_path"]=="blind_112"]
            if not rows: continue
            capture=Capture(backend)
            margins=[]
            def retain(device,cases):
                for value,margin,length in scorer(device,cases):
                    margins.append((value,float(margin)))
                    yield value,margin,length
            seed=block["seed"]
            paired=[(bank[row["id"]],seed) for row in rows]
            result=blind(capture,v60,retain,paired,112)
            expense=base["policy_paths"]["blind_112"]
            assert all(expense[key]==result[key] for key in ("generated","submitted","decode_requests"))
            iterator=iter(margins)
            for old,new,draw,(problem,_) in zip(rows,result["rows"],capture.draws,paired,strict=True):
                assert old["id"]==new["id"]==problem.id and old["answer"]==new["answer"] and old["correct"]==new["correct"]
                value=proposal(v60.short.complete_box(draw.text) or "",options(problem.question))
                margin=None
                if value is None: value,margin=next(iterator)
                assert new["answer"]==r"\boxed{"+value+"}"
                observations=dict(direct=margin is None,margin=margin,generated=len(draw.token_ids),finish=draw.finish_reason)
                records[f"{problem.id}/{seed}"]=observations
                counts[seed].update(n=1,direct=int(margin is None),correct=new["correct"],readout=int(margin is not None))
            assert next(iterator,None) is None
            sources[name]=digest
        assert all(s["n"]==35 for s in counts.values()) and len(records)==70
        atomic(path/"SHORT_CONFIDENCE.json",dict(records=records,by_seed=counts,source_batches=sources,
             independent=False,runner_sha256=portable_voc.hash_file(Path(__file__)),
             scope="Existing rank margin only on short responses requiring a paid choice readout; a directly produced numeric answer has no observed option margin. Original answers and complete component costs reproduced."))
        print(counts)


if __name__=="__main__":
    run(*(Path(x).resolve() for x in sys.argv[1:]))
