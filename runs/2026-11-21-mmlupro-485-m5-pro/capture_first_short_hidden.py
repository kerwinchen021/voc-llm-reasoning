"""Record context representations using only the paid first short draft and its question."""
import json
from pathlib import Path
import sys
from time import perf_counter

import mlx.core as mx
from mlx_lm.models.base import create_attention_mask
import numpy as np

from arc_short_vote_development import PROMPT
from mmlupro_blind_option_vectors import atomic
from mmlupro_exact_correction import stem
from mmlupro_route_confirmation import REG
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from run_short_draft_repair import prepare
import portable_voc

DEPTHS=(14,28)


def capture(b,rows):
    prompts=[];drafts=[]
    for q,d,_ in rows:
        p=b.prepare_control(stem(q["question"])+"\n\n"+PROMPT)
        assert len(p)==d["prompt_tokens"] and len(d["draft_ids"])>0
        prompts.append(p);drafts.append(d["draft_ids"])
    data=[p+ids for p,ids in zip(prompts,drafts,strict=True)]
    n=len(data);lens=np.array(list(map(len,data)));width=int(lens.max())
    began=perf_counter()
    core=b.model.model
    h=core.embed_tokens(mx.array([x+[0]*(width-len(x)) for x in data]))
    mask=create_attention_mask(h,None)
    pos=mx.arange(width)[None,:]
    end=mx.array(lens);start=mx.array(list(map(len,prompts)))
    valid=(pos>=mx.maximum(start,end-32)[:,None]) & (pos<end[:,None])
    blocks=[]
    for index,layer in enumerate(core.layers,1):
        h=layer(h,mask,None)
        if index not in DEPTHS:continue
        norm=core.norm(h).astype(mx.float32)
        tail=(norm*valid[:,:,None]).sum(axis=1)/valid.sum(axis=1)[:,None]
        last=norm[mx.arange(n),end-1]
        prompt_end=norm[mx.arange(n),start-1]
        blocks.extend([np.asarray(tail),np.asarray(last-prompt_end)])
    vectors=np.stack(blocks,axis=1)
    assert vectors.shape==(n,4,1024) and np.isfinite(vectors).all()
    return vectors,width,perf_counter()-began


def run(root,model):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _,plan,_,_,binding=inputs(root,model);b,_,_=v60.gate.backend_for(REG,plan)
    groups,sources=prepare(root)
    out=root/"short-draft-hidden-value-development";out.mkdir(exist_ok=True)
    reg=out/"REGISTRATION.json"
    seal=dict(model=binding["files"],sources=sources,depths=list(DEPTHS),runner=portable_voc.hash_file(Path(__file__)),
              scope="Replay the existing first 96-token draft before policy selection. For two transformer depths record the normalized last 32 draft-token mean and last token minus prompt-end. Charge full padded inputs for this explicit additional pass. No new generation, second-draft features or target labels.")
    if reg.exists():assert read(reg)==seal
    else:atomic(reg,seal)
    sha=portable_voc.hash_file(reg);hashes={};n=0
    for section,batches in groups.items():
        directory=out/section;directory.mkdir(exist_ok=True);receipts={}
        for name,rows in batches.items():
            output=directory/Path(name).with_suffix(".npz");meta=directory/name
            ids=[q["id"] for q,_,_ in rows];seed=rows[0][2]["seed"]
            if not meta.exists():
                vec,width,elapsed=capture(b,rows)
                temp=output.with_suffix(".next")
                with temp.open("wb") as f:np.savez_compressed(f,vectors=vec)
                temp.replace(output)
                atomic(meta,dict(ids=ids,seed=seed,width=width,seconds=elapsed,npz_sha256=portable_voc.hash_file(output),registration=sha))
            m=read(meta)
            assert (m["ids"],m["seed"],m["registration"])==(ids,seed,sha) and portable_voc.hash_file(output)==m["npz_sha256"]
            receipts[name]=portable_voc.hash_file(meta);n+=len(ids)
        hashes[section]=receipts
    assert n==188
    atomic(out/"CAPTURE.json",dict(states=n,independent=False,receipts=hashes,registration=sha))
    print(n,flush=True)


if __name__=="__main__":run(*(Path(s).resolve() for s in sys.argv[1:]))
