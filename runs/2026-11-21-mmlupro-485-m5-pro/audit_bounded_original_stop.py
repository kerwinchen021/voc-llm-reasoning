"""Choose an original STOP finalization cap on MMLU and replay it at ARC early states."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
from tokenizers import Tokenizer

from mmlupro_blind_option_vectors import atomic
from mmlupro_bounded_correction import proposal
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from probe_prompt_option_margin import PANELS
from stochastic_voc.short_path import complete_box
from voc_baseline.grading import grade_answer
import portable_voc

CAPS=(0,32,64,96,128,192,256)


def first_box(tokenizer,raw,values):
    if raw["action"]!="STOP":return None
    tokens=raw["answer"]["token_ids"]
    assert raw["cost"]["inference_calls"]==1 and len(tokens)==raw["cost"]["generated_tokens"]
    for i,token in enumerate(tokens[:max(CAPS)],1):
        if "}" not in tokenizer.decode([token],skip_special_tokens=True):continue
        text=complete_box(tokenizer.decode(tokens[:i],skip_special_tokens=True))
        if text:return i,proposal(text,values)
    return None


def account(out,raw,r,question,reference,tok):
    box=first_box(tok,raw,options(question["question"]));stop=raw["action"]=="STOP"
    for cap in CAPS:
        s=out.setdefault(str(cap),{}).setdefault(str(r["seed"]),Counter())
        attempt=stop and cap>0
        hit=r["correct"];gen=r["prefix_generated"];sub=r["prefix_submitted"]
        accepted=False
        if attempt:
            cutoff=min(cap,len(raw["answer"]["token_ids"]))
            if box is not None and box[0]<=cutoff:
                cutoff=box[0]
                if box[1] is not None:
                    accepted=True
                    hit=int(grade_answer(r"\boxed{"+box[1]+"}",question["answer"],question["grader"]).correct)
            gen+=cutoff;sub+=raw["cost"]["input_tokens_submitted"]
        if not accepted:
            gen+=r["generated"];sub+=r["submitted"]
        s.update(n=1,correct=hit,gen=gen,total=gen+sub,attempts=int(attempt),accepted=int(accepted),
                 fixes=int(hit>r["correct"]),losses=int(hit<r["correct"]),control_correct=reference["correct"],
                 control_gen=reference["output_tokens"],control_total=reference["output_tokens"]+reference["input_tokens_submitted"])


def roster(f):
    import json
    return {r["id"]:r for r in map(json.loads,f.read_text().splitlines())}


def run(root,model):
    tok=Tokenizer.from_file(str(model/"tokenizer.json"))
    old_diag=root/PANELS[1]/"metal"/"FIRST_STATE_READOUT.json";prior=read(old_diag)
    assert portable_voc.hash_file(model/"tokenizer.json")==prior["model"]["tokenizer.json"]
    training={}
    for study,key in zip(PANELS,("old","fresh"),strict=True):
        src=root/study;bank=roster(src/"cohort.jsonl");out={};training[key]=out
        assert portable_voc.hash_file(src/"metal"/"manifest.json")==prior[key]["manifest_sha256"]
        for f,h in read(src/"metal"/"manifest.json")["receipts"].items():
            for row in checked_batch(src/"metal"/"batches"/f,h)["arms"]["original70"]["rows"]:
                r=prior[key]["cases"][row["problem_id"]+"/"+str(row["seed"])]
                account(out,row["raw"],r,bank[row["problem_id"]],row,tok)
    def stats(c):return [s for d in training.values() for s in d[str(c)].values()]
    permitted=[c for c in CAPS if all(2*s["gen"]<=s["control_gen"] for s in stats(c))]
    def criterion(c):
        rows=stats(c)
        return min(s["correct"]-s["control_correct"] for s in rows),sum(s["correct"] for s in rows),-sum(s["total"] for s in rows)
    cap=max(permitted,key=criterion)
    data=root/"arc-author-train-numeric-development";actions=root/"arc-original-action-at-gate"
    gate=root/"native-thinking-end-development";original=root/"arc-short-vote-development"
    ai,gi,oi=[read(x/"AUDIT.json")["receipts"] for x in (actions,gate,original)]
    transfer={};tails=Counter()
    for group,src in read(data/"AUDIT.json")["panels"].items():
        bank=roster(data/src["file"]);out={};transfer[group]=out
        for name,h in ai.items():
            if not name.startswith(group+"-"):continue
            full=checked_batch(actions/"batches"/name,h)["rows"];early=checked_batch(gate/"batches"/name,gi[name])["rows"]
            ctrl=checked_batch(original/"batches"/name,oi[name])["arms"]["original70"]["rows"]
            for a,e,c in zip(full,early,ctrl,strict=True):
                qid=a["id"];assert qid==e["id"]==c["problem_id"]
                r=dict(e["readout"],seed=e["seed"],correct=e["correct"],prefix_generated=e["length"],prefix_submitted=len(e["state"]["prompt"]))
                if a["action"]=="STOP":
                    raw=a["raw"];tails.update(n=1,at_4096=int(raw["cost"]["generated_tokens"]==4096))
                account(out,a["raw"],r,bank[qid],c,tok)
    atomic(actions/"BOUNDED_STOP.json",dict(training=training,selected_cap=cap,all_transfer_caps=transfer,original_stop_tails=tails,
            independent=False,runner_sha256=portable_voc.hash_file(Path(__file__)),mmlu_source_sha256=portable_voc.hash_file(old_diag),
            arc_source_sha256=portable_voc.hash_file(actions/"AUDIT.json"),
            scope="Use the exact original STOP request up to the first complete numeric box or a fixed cap. If its box is absent or off-menu score options using the saved gate context and charge that entire extra read. Other Q actions use the numeric readout. Pick cap on both prior MMLU panels under each seed budget; ARC is development transfer. Recombination of measured traces, no pipeline wall time."))
    print(cap,{k:v[str(cap)] for k,v in transfer.items()},tails)


if __name__=="__main__":run(*(Path(x).resolve() for x in sys.argv[1:]))
