"""Freeze a new disjoint 96-question development panel before running direct-box fallback."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME="mmlu-author-unused-direct-fallback"
def run(root):
    bank_dir=root/"mmlu-author-nontest-development"
    receipt=read(bank_dir/"EXPOSURE_AUDIT.json")
    source=bank_dir/receipt["cohort"]
    assert receipt["role"]=="development_only" and portable_voc.hash_file(source)==receipt["cohort_sha256"]
    old=root/"mmlu-author-dev-blind-fusion-replication"
    proof_file=root/"mmlu-author-dev-direct-short-fallback"/"AUDIT.json"
    proof=read(proof_file)
    assert not proof["independent"] and proof["real_fallback_outputs"]==36
    assert all(s["delta_pp"]>=.1 and s["generated_saving_pct"]>=50. for s in proof["by_seed"].values())
    files=[old/"cohort.jsonl",root/"mmlu-author-dev-cap432-live"/"cohort.jsonl",root/"mmlu-author-dev-paired-probe"/"cohort.jsonl"]
    used={r["id"] for f in files for r in map(json.loads,f.read_text().splitlines())}
    assert len(used)==224
    # Also exclude every matching author question found in any other existing experiment roster.
    for f in sorted(root.glob("*/*.jsonl")):
        if f==source or f.parent.name==NAME or "cohort" not in f.name:continue
        local_ids={row.get("id") for row in map(json.loads,f.read_text().splitlines())}
        used.update(qid for qid in local_ids if isinstance(qid,str) and qid.startswith("mmlu:"))
    candidates=[r for r in map(json.loads,source.read_text().splitlines()) if r["source_split"]=="auxiliary_train" and r["id"] not in used]
    selected=sorted(candidates,key=lambda r:sha256((NAME+"|"+r["id"]).encode()).digest())[:96]
    assert len({r["id"] for r in selected})==len(selected)==96
    out=root/NAME;out.mkdir(exist_ok=True)
    roster=out/"cohort.jsonl"
    payload="".join(json.dumps(r,ensure_ascii=False)+"\n" for r in selected)
    seal=dict(model=read(old/"REGISTRATION.json")["model"],original=read(old/"REGISTRATION.json")["original"],
        seeds=[103303,103307],arms=["original70","direct_box_fallback"],batch_size=8,roster_sha256=sha256(payload.encode()).hexdigest(),
        source_sha256=portable_voc.hash_file(source),fusion_registration=portable_voc.hash_file(old/"REGISTRATION.json"),
        live_worker_sha256=portable_voc.hash_file(Path(__file__).with_name("direct_box_fallback_live.py")),
        selection_audit_sha256=portable_voc.hash_file(proof_file),excluded_mmlu_ids=len(used),eligible=len(candidates),
        source_split="auxiliary_train",independent=False,selection="First 96 by SHA256 of fixed study name and author ID. No answer-dependent choice.",
        criteria="For both seeds separately, accuracy +0.10 pp and >=50% fewer generated versus paired Original70. Meter all submitted and generated tokens and actual wall time. No adaptive stopping or alternate candidate on this cohort.")
    protocol=out/"REGISTRATION.json"
    if protocol.exists():assert read(protocol)==seal and roster.read_text()==payload
    else:roster.write_text(payload);atomic(protocol,seal)
    print(len(used),len(candidates),len(selected),seal["roster_sha256"])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
