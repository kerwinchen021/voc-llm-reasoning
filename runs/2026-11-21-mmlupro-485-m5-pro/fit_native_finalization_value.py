"""Learn when to pay the exact Original70 action instead of a constrained numeric answer."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

from mmlupro_blind_option_vectors import atomic
from mmlupro_frozen_q_routing import q_features
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from probe_prompt_option_margin import PANELS
from voc_controller.state import State
import portable_voc

PRICES=(0.,.05,.1,.2,.4,.8,1.6,3.2,6.4)


def case(q,state,r,short_hit,full_hit,full_gen,full_sub,control):
    qid=state.problem_id;seed=state.prefix_seed
    scores=np.sort(r["scores"])[::-1]
    p=np.exp(scores-scores[0]);p/=p.sum()
    features=np.r_[q_features(q,state),len(state.prompt),len(state.reasoning),state.finish_reason=="think_end"]
    extra=[len(scores),scores[0],scores[0]-scores[1],scores[0]-scores[-1],-p@np.log(p)]
    return dict(id=qid,seed=seed,pre=features,paid=np.r_[features,extra],short_hit=short_hit,full_hit=full_hit,
                short_gen=len(state.reasoning)+r["generated"],short_sub=len(state.prompt)+r["submitted"],
                full_gen=full_gen,full_sub=full_sub,read_gen=r["generated"],read_sub=r["submitted"],
                control_hit=control["correct"],control_gen=control["output_tokens"],control_sub=control["input_tokens_submitted"])


def training(root,q):
    report=read(root/PANELS[1]/"metal"/"FIRST_STATE_READOUT.json")
    panels=[]
    for name,section in zip(PANELS,("old","fresh"),strict=True):
        path=root/name/"metal";ref=report[section];rows=[]
        assert portable_voc.hash_file(path/"manifest.json")==ref["manifest_sha256"]
        for f,digest in sorted(read(path/"manifest.json")["receipts"].items()):
            block=checked_batch(path/"batches"/f,digest)
            for o in block["arms"]["original70"]["rows"]:
                st=State.from_dict(o["original_state"]);r=ref["cases"][st.problem_id+"/"+str(st.prefix_seed)]
                assert (o["correct"],o["output_tokens"],o["input_tokens_submitted"])==(r["original_correct"],r["original_gen"],r["original_sub"])
                rows.append(case(q,st,r,r["correct"],o["correct"],o["output_tokens"],o["input_tokens_submitted"],o))
        panels.append(rows)
    assert all(len(rows)==192 for rows in panels)
    assert {r["id"] for r in panels[0]}.isdisjoint(r["id"] for r in panels[1])
    return panels


def predict(train,test,mode):
    x=np.stack([r[mode] for r in train]);z=np.stack([r[mode] for r in test])
    y=[[int(r["full_hit"])-int(r["short_hit"]),(r["full_gen"]+(r["read_gen"] if mode=="paid" else 0)-r["short_gen"])/1024.] for r in train]
    model=make_pipeline(StandardScaler(),Ridge(alpha=30))
    model.fit(x,y,ridge__sample_weight=np.full(len(train),.5))
    return model.predict(z)


def metrics(rows,pred,price,mode):
    out=defaultdict(Counter)
    for r,(gain,extra_cost) in zip(rows,pred,strict=True):
        full=price is not None and gain>price*max(0,extra_cost)
        if full:
            gen=r["full_gen"]+(r["read_gen"] if mode=="paid" else 0)
            sub=r["full_sub"]+(r["read_sub"] if mode=="paid" else 0)
            hit=r["full_hit"]
        else:gen,sub,hit=r["short_gen"],r["short_sub"],r["short_hit"]
        out[str(r["seed"])].update(n=1,correct=int(hit),gen=int(gen),total=int(gen+sub),full=int(full),control_correct=int(r["control_hit"]),
                                   control_gen=r["control_gen"],control_total=r["control_gen"]+r["control_sub"])
    return out


def transfer_rows(root,q):
    src=root/"arc-original-action-at-gate";g=root/"native-thinking-end-development";o=root/"arc-short-vote-development"
    audits=[read(path/"AUDIT.json") for path in (src,g,o)]
    groups=defaultdict(list)
    for f,h in sorted(audits[0]["receipts"].items()):
        full=checked_batch(src/"batches"/f,h)
        gate=checked_batch(g/"batches"/f,audits[1]["receipts"][f])
        ctrl=checked_batch(o/"batches"/f,audits[2]["receipts"][f])["arms"]["original70"]
        panel=f.rsplit("-",2)[0]
        for action,early,control in zip(full["rows"],gate["rows"],ctrl["rows"],strict=True):
            st=State.from_dict(early["state"]);assert st.problem_id==action["id"]==control["problem_id"]
            groups[panel].append(case(q,st,early["readout"],early["correct"],action["correct"],action["generated"],action["submitted"],control))
    return groups


def run(root,model):
    portable_voc.bridge()
    q,*_=inputs(root,model)
    panels=training(root,q);trials=[]
    for mode in ("pre","paid"):
        preds=[predict(panels[1-i],panels[i],mode) for i in (0,1)]
        for price in (None,*PRICES):
            held=[metrics(rows,p,price,mode) for rows,p in zip(panels,preds,strict=True)]
            stats=[s for a in held for s in a.values()]
            trials.append(dict(mode=mode,price=price,held=held,feasible=all(2*s["gen"]<=s["control_gen"] for s in stats),
                rank=[min(s["correct"]-s["control_correct"] for s in stats),sum(s["correct"] for s in stats),-sum(s["total"] for s in stats)]))
    selected=max((t for t in trials if t["feasible"]),key=lambda t:t["rank"])
    groups=transfer_rows(root,q);alltrain=panels[0]+panels[1];result={}
    for p,rows in groups.items():
        pred=predict(alltrain,rows,selected["mode"])
        result[p]=metrics(rows,pred,selected["price"],selected["mode"])
    out=root/"arc-original-action-at-gate"/"VALUE_TRANSFER.json"
    sources=[root/PANELS[1]/"metal"/"FIRST_STATE_READOUT.json",out.with_name("AUDIT.json")]
    atomic(out,dict(independent=False,training_questions=192,training_states=384,q=q.sha256,selected=selected,
         trials=trials,transfer=result,source_sha256={x.name:portable_voc.hash_file(x) for x in sources},
         runner_sha256=portable_voc.hash_file(Path(__file__)),scope="Two MMLU 96-question panels leave each other out to choose price and feature timing. ARC training data only evaluated after selection. Use learned incremental correctness and output costs of the actual Q action at the same state. Post-readout decisions pay the readout on every branch. Recombining measured subbatches is replay; end-to-end timing and decoding with changed subbatches not verified."))
    print(selected["mode"],selected["price"],result)


if __name__=="__main__":run(*(Path(x).resolve() for x in sys.argv[1:]))
