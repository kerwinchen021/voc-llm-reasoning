"""Read numeric answers at intermediate Qwen layers using one physical shared prefix."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys
from time import perf_counter

import mlx.core as mx
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import make_prompt_cache, KVCache
import numpy as np

from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG, options
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from probe_prompt_option_margin import PANELS
from voc_baseline.grading import grade_answer
from voc_controller.state import State
import portable_voc

DEPTHS = (14, 21, 25, 28)
COEFFICIENTS = (-1., -.5, .5, 1.)
MARGINS = (0., .1, .3, .6, 1., 2.)


def forward(model, ids, caches, positions):
    core = model.model
    h = core.embed_tokens(ids)
    mask = create_attention_mask(h, caches[0])
    grabbed = {}
    for i, (layer, cache) in enumerate(zip(core.layers, caches, strict=True), 1):
        h = layer(h, mask, cache)
        if i in DEPTHS:
            grabbed[i] = core.norm(h)[positions]
    assert len(core.layers) == DEPTHS[-1]
    return grabbed


def option_scores(model, prompt, suffixes):
    assert model.args.tie_word_embeddings
    head = model.model.embed_tokens.as_linear
    caches = make_prompt_cache(model)
    pre = forward(model, mx.array([prompt]), caches, (0, -1))
    n = len(suffixes)
    width = max(map(len, suffixes))-1
    forks = []
    for cache in caches:
        assert isinstance(cache, KVCache)
        key, val, length = cache.state
        assert length == len(prompt)
        fork = KVCache()
        fork.state = tuple(mx.broadcast_to(a[:,:,:length,:], (n,*a[:,:,:length,:].shape[1:])) for a in (key,val)) + (length,)
        forks.append(fork)
    positions = [(i,j,t) for i,s in enumerate(suffixes) for j,t in enumerate(s[1:])]
    first = mx.array([s[0] for s in suffixes])
    if width:
        ix, step, target = [mx.array(a) for a in zip(*positions, strict=True)]
        ids = mx.array([s[:-1] + [0]*(width+1-len(s)) for s in suffixes])
        ends = forward(model, ids, forks, (ix,step))
    out = {}
    for depth, h in pre.items():
        logits = head(h).astype(mx.float32)
        ll = np.asarray(logits[first]-mx.logsumexp(logits)).copy()
        if width:
            tail = head(ends[depth]).astype(mx.float32)
            later = np.asarray(tail[mx.arange(len(positions)),target] - mx.logsumexp(tail,axis=1))
            for (i,_,_), v in zip(positions,later,strict=True):
                ll[i] += v
        out[str(depth)] = (ll/np.asarray(list(map(len,suffixes)))).tolist()
    return out, len(prompt)+n*width


def sources(root):
    first = root/PANELS[1]/"metal/FIRST_STATE_READOUT.json"
    ref = read(first)
    paths = [first]
    groups = {}
    for panel, name in zip(("old","fresh"), PANELS, strict=True):
        folder=root/name
        ro=folder/"cohort.jsonl"; m=folder/"metal/manifest.json"
        assert portable_voc.hash_file(ro)==ref[panel]["roster_sha256"] and portable_voc.hash_file(m)==ref[panel]["manifest_sha256"]
        subjects={r["id"]:r for r in map(json.loads,ro.read_text().splitlines())}
        batches={}
        for file,h in sorted(read(m)["receipts"].items()):
            block=checked_batch(folder/"metal/batches"/file,h)
            rows=[]
            for r in block["arms"]["original70"]["rows"]:
                st=State.from_dict(r["original_state"])
                key=f"{st.problem_id}/{st.prefix_seed}"; old=ref[panel]["cases"][key]
                assert (r["output_tokens"], r["input_tokens_submitted"],r["correct"])==(old["original_gen"],old["original_sub"],old["original_correct"])
                full=(r["output_tokens"],r["input_tokens_submitted"],int(r["correct"]))
                rows.append((st,subjects[st.problem_id],old,full,full))
            batches[file]=rows
        paths.extend((ro,m));groups[panel]=batches
    data=root/"arc-author-train-numeric-development"
    folders=[root/f for f in ("native-thinking-end-development","arc-short-vote-development","arc-original-action-at-gate")]
    audits=[read(f/"AUDIT.json") for f in folders];paths.extend(f/"AUDIT.json" for f in folders)
    for panel, info in read(data/"AUDIT.json")["panels"].items():
        ro=data/info["file"];assert portable_voc.hash_file(ro)==info["roster_sha256"]
        subjects={r["id"]:r for r in map(json.loads,ro.read_text().splitlines())};batches={}
        for file in sorted(audits[0]["receipts"]):
            if not file.startswith(panel+"-"):continue
            g,c,a=[checked_batch(f/"batches"/file,z["receipts"][file]) for f,z in zip(folders,audits,strict=True)]
            rows=[]
            for early,ctrl,act in zip(g["rows"],c["arms"]["original70"]["rows"],a["rows"],strict=True):
                st=State.from_dict(early["state"])
                assert st.problem_id==ctrl["problem_id"]==act["id"] and st.prefix_seed==ctrl["seed"]==act["seed"]
                rows.append((st,subjects[st.problem_id],early["readout"],(act["generated"],act["submitted"],int(act["correct"])),
                             (ctrl["output_tokens"],ctrl["input_tokens_submitted"],int(ctrl["correct"]))))
            batches[file]=rows
        paths.append(ro);groups[panel]=batches
    return groups,{str(f.relative_to(root)):portable_voc.hash_file(f) for f in paths}


def measure(b,short,entry):
    state,q,old,full,control=entry
    start=perf_counter()
    offered=options(q["question"])
    prompt=short.complete_state_input(b,state)+b.encode("\n\nFinal answer: "+r"\boxed{")
    suffixes=[b.encode(v+"}") for v in offered]
    scores,submitted=option_scores(b.model,prompt,suffixes)
    elapsed=perf_counter()-start
    actual=np.asarray(scores[str(DEPTHS[-1])]);error=float(max(abs(actual-np.asarray(old["scores"]))))
    if error>1.e-4 or int(actual.argmax())!=old["choice"] or submitted!=old["submitted"]:
        raise ValueError(f"Last layer differs from the archived decoder for {state.problem_id}: max error {error}, choice {int(actual.argmax())}/{old['choice']}, submitted {submitted}/{old['submitted']}")
    hits=[int(grade_answer(r"\boxed{"+v+"}",q["answer"],q["grader"]).correct) for v in offered]
    assert sum(hits)==1
    return dict(id=state.problem_id,seed=state.prefix_seed,scores=scores,hits=hits,lengths=list(map(len,suffixes)),
                last_layer_error=error,seconds=elapsed,submitted=submitted,prefix_gen=len(state.reasoning),prefix_sub=len(state.prompt),
                full=full,control=control)


def evaluate(data, depth, alpha, margin):
    scores=defaultdict(Counter)
    for r in data:
        last=np.array(r["scores"]["28"]);early=np.array(r["scores"][str(depth)])
        mixed=last+alpha*(last-early)
        top,second=np.argsort(-mixed,kind="stable")[:2]
        accept=mixed[top]-mixed[second]>=margin
        # Same exact generated prefix on either branch. The alternative full-action
        # receipt already includes that prefix. Always pay the (single) readout.
        if accept:
            gen,sub,hit=r["prefix_gen"],r["prefix_sub"],r["hits"][top]
        else:
            gen,sub,hit=r["full"]
        gen+=r["lengths"][top]
        sub+=r["submitted"]
        cg,cs,ch=r["control"]
        scores[r["seed"]].update(n=1,correct=hit,generated=gen,total=gen+sub,
                                  control_correct=ch,control_generated=cg,control_total=cg+cs,
                                  early=int(accept),changed_vs_final=int(top!=last.argmax()))
    return scores


def run(root,model):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _,plan,_,_,binding=inputs(root,model)
    groups,hashes=sources(root)
    b,_,_=v60.gate.backend_for(REG,plan)
    out=root/"native-layer-readout-development";out.mkdir(exist_ok=True)
    reg=out/"REGISTRATION.json"
    design=dict(q=binding["original_q"],model=binding["files"],sources=hashes,depths=list(DEPTHS),coefficients=list(COEFFICIENTS),
                margins=list(MARGINS),runner=portable_voc.hash_file(Path(__file__)),scope="Score the same tokenized numerical suffixes after 14/21/25/28 layers with tied output head and final RMSNorm. Shared cache; one emitted suffix per decision. Choose a contrast coefficient and abstention margin on old MMLU96 by worst-seed gain subject to each generation budget. On abstention run actual Q action at the observed state, paying readout and full action. Other cohorts are transfer development only.")
    if reg.exists():assert read(reg)==design
    else:atomic(reg,design)
    digest=portable_voc.hash_file(reg);results={};receipts={}
    for panel,batches in groups.items():
        directory=out/panel;directory.mkdir(exist_ok=True);data=[];files={}
        for file,rows in batches.items():
            target=directory/file
            if not target.exists():
                atomic(target,dict(registration=digest,rows=[measure(b,v60.short,r) for r in rows]))
            item=read(target);assert item["registration"]==digest
            assert [(r["id"],r["seed"]) for r in item["rows"]]==[(r[0].problem_id,r[0].prefix_seed) for r in rows]
            data.extend(item["rows"]);files[file]=portable_voc.hash_file(target)
        receipts[panel]=files
        if panel=="old":
            trials=[]
            for depth,alpha in [(28,0.)]+[(d,a) for d in DEPTHS[:-1] for a in COEFFICIENTS]:
                for threshold in MARGINS:
                    ev=evaluate(data,depth,alpha,threshold)
                    if all(2*s["generated"]<=s["control_generated"] for s in ev.values()):
                        rank=[min(s["correct"]-s["control_correct"] for s in ev.values()),sum(s["correct"] for s in ev.values()),-sum(s["total"] for s in ev.values())]
                        trials.append(dict(depth=depth,alpha=alpha,margin=threshold,rank=rank))
            best=max(trials,key=lambda t:t["rank"])
        results[panel]=dict(selected=evaluate(data,best["depth"],best["alpha"],best["margin"]),
                            final_only_same_margin=evaluate(data,28,0,best["margin"]),
                            standalone_layers={d:evaluate(data,d,-1.,0.) for d in DEPTHS},
                            max_final_error=max(r["last_layer_error"] for r in data),
                            readout_seconds=sum(r["seconds"] for r in data))
        print(panel,best,[r["correct"] for r in results[panel]["selected"].values()],flush=True)
    atomic(out/"AUDIT.json",dict(independent=False,chosen=best,by_panel=results,training_trials=trials,receipts=receipts,
                                 registration=digest,scope="Physical four-depth readout times. Prefix and original action are from state-matched receipts. Whole-policy routing and batching wall time unmeasured."))


if __name__=="__main__":run(*(Path(s).resolve() for s in sys.argv[1:]))
