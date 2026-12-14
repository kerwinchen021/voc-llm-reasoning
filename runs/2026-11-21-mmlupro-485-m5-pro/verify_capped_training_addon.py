"""Build the incremental collection package and verify both branches with real old receipts."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sysconfig
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED,ZipFile,ZipInfo


def write_json(path,data):
    path.write_text(json.dumps(data,indent=2)+"\n")


def checked(root,model,python):
    study=root/"mmlu-next-action-training"
    base=study/"panfeng-action-training-phase1.zip"
    phase2=study/"panfeng-action-training-phase2-addon.zip"
    digest=lambda p:sha256(p.read_bytes()).hexdigest()
    assert digest(base)=="69d673b28bb455646db2aa025b4d8e8bd49a0a042bb11a5357cb254750657d36"
    assert digest(phase2)==json.loads((study/"PHASE2_TRANSPORT.json").read_text())["addon_sha256"]
    dest=study/"capped-action-cpu-check";dest.mkdir(exist_ok=True)
    files={s:(root/s).read_bytes() for s in ("continue_capped_short_draft.py","run_phase1_capped_continuations.py")}
    seal=json.loads((root/"short-draft-continuation-development/REGISTRATION.json").read_text())
    assert sha256(files["continue_capped_short_draft.py"]).hexdigest()==seal["runner"]
    files["capped_action.sh"]=b'''#!/bin/sh
set -eu
cd "$(dirname "$0")"
sha256sum --quiet --check SHA256SUMS
sha256sum --quiet --check PHASE2_SHA256SUMS
sha256sum --quiet --check CAPPED_ACTION_SHA256SUMS
export PYTHONPATH="$PWD/base"
export HF_HUB_OFFLINE=1
for arg in "$@"; do
    if [ "$arg" = "--model" ]; then : "${CUDA_VISIBLE_DEVICES:?Set the single leased card for collection}"; fi
done
exec "${VOC_PYTHON:-/venv/main/bin/python}" run_phase1_capped_continuations.py "$PWD" "$@"
'''
    files["CAPPED_ACTION_SHA256SUMS"]="".join(sha256(b).hexdigest()+"  "+n+"\n" for n,b in sorted(files.items())).encode()
    archive=study/"panfeng-capped-action-addon.zip";tmp=archive.with_suffix(".next")
    with ZipFile(tmp,"w") as out:
        for n,b in sorted(files.items()):out.writestr(ZipInfo(n,(2026,11,22,0,0,0)),b,compress_type=ZIP_DEFLATED)
    with TemporaryDirectory() as d:
        package=Path(d)/"package";package.mkdir();names=set()
        for p in (base,phase2,tmp):
            with ZipFile(p) as z:
                assert z.testzip() is None and names.isdisjoint(z.namelist())
                names.update(z.namelist());z.extractall(package)
        from run_short_draft_repair import prepare
        batches,_=prepare(root)
        chosen=next(((n,row) for n,b in sorted(batches["ARC-Challenge"].items()) for row in b if row[1]["finish"]=="length"))
        name,row=chosen
        write_json(package/"fixture.json",row)
        subprocess.run([str(python),str(Path(__file__).resolve()),"isolated",str(package),str(model),str(study),str(dest)],
                       cwd=package,check=True,env={**os.environ,"PYTHONPATH":os.pathsep.join([str(package/"base"),sysconfig.get_path("purelib")]),"HF_HUB_OFFLINE":"1"})
    tmp.replace(archive)
    output=dict(status="waiting_for_phase1_counts",cuda_calls=0,added_reserved_minutes=0,
        phase1_zip=digest(base),phase2_zip=digest(phase2),addon_sha256=digest(archive),validator=digest(Path(__file__)),
        cpu_positive_fixture=dict(panel="ARC-Challenge",source_batch=name,id=row[0]["id"],seed=row[2]["seed"],
                                  receipt=digest(dest/"REAL_CAPPED_CPU.json")),
        stage_smoke=digest(dest/"phase1-smoke/AUDIT.json"),
        usage="Unpack all three zips into one directory. First use sh capped_action.sh VERIFIED_PHASE1_OUTPUT to count capped drafts without loading the model. Once eligible jobs are scheduled on the authorized single GPU, set CUDA_VISIBLE_DEVICES to that card and run sh capped_action.sh VERIFIED_PHASE1_OUTPUT --model MODEL_DIR --output NEW_OUTPUT. Times and costs are separate from phase 1/repair. This add-on consumes only phase-one saved first drafts.")
    write_json(study/"CAPPED_ACTION_TRANSPORT.json",output)


def isolated(package,model,study,dest):
    from unittest.mock import patch
    # Simulate an installation without MLX; Transformers probes optional modules via find_spec.
    sys.modules.update(mlx=None,mlx_lm=None)
    sys.path[:]=[str(package),str(package/"base")]+[p for p in sys.path if p!=str(Path(__file__).resolve().parent)]
    from run_phase1_capped_continuations import run
    from continue_capped_short_draft import collect, values
    from mmlupro_fusion_replication_portable import load_package
    from torch_voc_backend import TorchVoCBackend
    from voc_baseline.config import ModelConfig
    from stochastic_voc import evidence_restart as v60
    import torch,portable_voc
    torch.set_num_threads(2)
    parent=study/"torch-old-smoke";smoke=dest/"phase1-smoke"
    with patch("run_phase1_capped_continuations.TorchVoCBackend",side_effect=AssertionError("No eligible state")):
        assert run(package,parent,smoke=True)["new_calls"]==0
        run(package,parent,model,smoke,True)
        audit=(smoke/"AUDIT.json").read_bytes()
        run(package,parent,model,smoke,True)
        assert audit==(smoke/"AUDIT.json").read_bytes()
    try:run(package,parent)
    except AssertionError:pass
    else:raise AssertionError("CPU smoke accepted as CUDA training source")
    prepared,*_=load_package(package/"base",model)
    q,_,sampling,_,model_binding=prepared
    row=json.loads((package/"fixture.json").read_text());question,first,ctrl=row
    file=dest/"REAL_CAPPED_CPU.json"
    if file.exists():
        record=json.loads(file.read_text());assert record["action"]==portable_voc.hash_file(package/"continue_capped_short_draft.py")
        assert record["model"]==model_binding and record["q"]==q.sha256 and record["id"]==question["id"]
        result=record["result"]
    else:
        backend=TorchVoCBackend(ModelConfig(id=str(model),revision=portable_voc.REVISION,device="cpu",dtype="float16",local_files_only=True),sampling)
        result=collect(backend,v60.short,[row])
    assert len(result["rows"])==1
    a=result["rows"][0];i,v,c=values(question,first,ctrl,a)
    assert a["id"]==question["id"] and 0<len(a["tail_ids"])<=96 and result["seconds"]>0
    rec=dict(id=question["id"],q=q.sha256,model=model_binding,action=portable_voc.hash_file(package/"continue_capped_short_draft.py"),
             result=result,first=i.tolist(),extended=v.tolist(),original=c.tolist(),scope="One old Metal draft, second segment actually sampled on Torch CPU. Not a GPU benchmark or training record.")
    write_json(file,rec)


if __name__=="__main__":
    mode,*args=sys.argv[1:]
    if mode=="isolated":isolated(*[Path(s).resolve() for s in args])
    else:checked(Path(args[0]).resolve(),Path(args[1]).resolve(),Path(args[2]).absolute())
