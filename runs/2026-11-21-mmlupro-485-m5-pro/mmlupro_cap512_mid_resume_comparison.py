"""Compare the three continuation limits on identical completed development states."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from tokenizers import Tokenizer

from mmlupro_cap512_continuation import NAME as SHORT, account
from mmlupro_cap512_long_resume import NAME as LONG
from mmlupro_cap512_mid_resume import NAME as MID
from mmlupro_cap512_mid_resume_routing import audit_attempt
from mmlupro_initial_cap_checkpoint import checked_batch, controls, reconcile
from mmlupro_v60_submitted_audit import read
import portable_voc


def run(root):
    directory = root/MID
    manifest = read(directory/"manifest.json")
    audit = directory/"AUDIT.json"
    finished = manifest["status"]=="complete"
    captured = read(audit)["batches"] if finished else None
    sampled = set(captured) if finished else {p.name for p in (directory/"batches").glob("*.json")}
    short = root/SHORT/"AUDIT.json"
    long = root/LONG/"ACQUISITION.json"
    short_hashes,long_hashes = (read(p)["batches"] for p in (short,long))
    _,questions,_,batches = controls(root,"477")
    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    by_seed,comparisons,hashes = defaultdict(lambda:defaultdict(Counter)),defaultdict(Counter),{}
    for name,ids,seed,_,base,_ in batches:
        if name not in sampled:
            continue
        raw = (directory/"batches"/name).read_bytes()
        hashes[name] = sha256(raw).hexdigest()
        if finished:
            assert hashes[name]==captured[name]
        mid = json.loads(raw)
        prior = checked_batch(short.parent/"batches"/name,short_hashes[name])
        later = checked_batch(long.parent/"batches"/name,long_hashes[name])
        for evidence in (mid,prior,later):
            assert (evidence["ids"],evidence["seed"])==(ids,seed)
        assert mid["anchors"]==[short_hashes[name],long_hashes[name]]
        costs = reconcile(base,tokenizer)
        for qid,row,lo,trial,hi,cost in zip(ids,base["rows"],prior["trials"]["224"],mid["rows"],
                                             later["rows"],costs,strict=True):
            assert (row["id"],row["seed"])==(qid,seed)
            assert (trial is None)==(lo is None)==(hi is None)
            if trial is None:
                continue
            audit_attempt(trial,questions[qid],tokenizer)
            triples = [account(row,receipt,cost[2])[1] for receipt in (lo,trial,hi)]
            for limit,receipt,(hit,generated,submitted) in zip((224,320,512),(lo,trial,hi),triples,strict=True):
                by_seed[seed][limit].update(states=1,correct=int(hit),generated=int(generated),
                    submitted=int(submitted),readout_used=int(not receipt["complete"]))
            first,mid_hit,long_hit = (int(triple[0]) for triple in triples)
            comparisons[seed].update(
                adds_vs_224=int(mid_hit>first),loses_vs_224=int(mid_hit<first),
                adds_vs_512=int(mid_hit>long_hit),loses_vs_512=int(mid_hit<long_hit),
                exclusive_320_hit=int(mid_hit>max(first,long_hit)),
                exclusive_512_hit=int(long_hit>max(first,mid_hit)),
                excess_320_vs_224=int(triples[1][1]-triples[0][1]),
                saved_320_vs_512=int(triples[2][1]-triples[1][1]))
    attempts = sum(limits[320]["states"] for limits in by_seed.values())
    assert hashes.keys()==sampled and attempts<=151
    if finished:
        assert len(hashes)==120 and attempts==151
    output = directory/("CAP_COMPARISON.json" if finished else "CAP_COMPARISON_PARTIAL.json")
    staged = output.with_suffix(".next")
    staged.write_text(json.dumps(dict(completed_acquisition=finished,batches=hashes,attempts=attempts,
        by_seed=by_seed,comparison=comparisons,registration=manifest["registration"],
        runner=portable_voc.hash_file(Path(__file__)),
        scope="Same capped question and seed at each continuation limit. Direct numerical readout "
        "is adopted if the continuation has no complete legal box. All generations and repeated "
        "submissions are charged. A partial report describes available batches only and does not "
        "select or evaluate a policy."),indent=2)+"\n")
    staged.replace(output)
    print(json.dumps(dict(attempts=attempts,completed=finished,comparison=comparisons),indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]))
