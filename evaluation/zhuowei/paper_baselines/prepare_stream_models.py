"""Collect real development exits, fit probes, calibrate and freeze a MATH stream-policy bundle."""
import argparse
from contextlib import closing
from functools import lru_cache
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from evaluation.zhuowei.grading import grade_answer
from evaluation.zhuowei.paper_baselines import run_paired as previous
from evaluation.zhuowei.paper_baselines import stream_fit

STUDY = ROOT/"results/v68-remaining-baselines"
QUESTIONS = ROOT/"results/v68-fixed-budget-transfer/dev"
HOLDOUT_IDS = ROOT/"evaluation/zhuowei/holdout50/selected_ids.txt"
REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
GOLD = ROOT/f".cache/huggingface/hub/datasets--HuggingFaceH4--MATH-500/snapshots/{REVISION}/test.jsonl"
GOLD_SHA = "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encoded(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)+"\n").encode()


def atomic_bytes(path, data):
    tmp = path.with_name(path.name+".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def frozen_write(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Frozen artifact differs: {path}")
    else:
        atomic_bytes(path, data)


def questions():
    if sha(GOLD) != GOLD_SHA:
        raise ValueError("Pinned MATH-500 dataset digest differs")
    rows = [json.loads(l) for l in (QUESTIONS/"questions.jsonl").read_text().splitlines()]
    ids = [r["problem_id"] for r in rows]
    if len(set(ids)) != len(ids) or len(ids) != 24 or ids != (QUESTIONS/"ids.txt").read_text().splitlines():
        raise ValueError("Expected the 24 registered fixed-budget development questions")
    if set(ids) & set(HOLDOUT_IDS.read_text().splitlines()):
        raise ValueError("A development question occurs on the formal 50-question panel")
    gold = {}
    dev_texts = {r["problem_id"]: r["problem"] for r in rows}
    for line in GOLD.read_bytes().splitlines():
        r = json.loads(line)
        qid = "math500:"+r["unique_id"]
        if qid in dev_texts:
            if qid in gold or r["problem"] != dev_texts[qid]:
                raise ValueError(f"Development question text or ID mismatch for {qid}")
            gold[qid] = r["answer"]
    if set(gold) != set(ids):
        raise ValueError("Development questions missing from pinned MATH-500")
    return dev_texts, gold


def registry(questions, online, revision):
    fit,cal = stream_fit.split_ids(questions)
    source = [Path(__file__), Path(online.__file__), Path(online.__file__).with_name("deer.py"), Path(stream_fit.__file__),
              Path(stream_fit.__file__).with_name("stream_rules.py"), Path(previous.__file__),
              ROOT/"evaluation/zhuowei/grading.py",
              previous.HARNESS/"controller/v68/scripts/voc_controller.py",
              previous.HARNESS/"inference/run_math500.py"]
    # Include local modules imported by the collector when they supply inference code.
    for rel in getattr(online, "DEV_DEPENDENCIES", ()):
        source.append(ROOT/rel)
    weights = previous.HARNESS/"controller/v68/model"
    source.extend(weights/name for name in ("pca.pt","voc_v68_controller.json","voc_v68_controller.npz"))
    return dict(format="math-stream-dev-v1", dataset_revision=REVISION, dataset_sha256=GOLD_SHA,
                registered_ids_sha256=sha(QUESTIONS/"ids.txt"), question_text_sha256=sha(QUESTIONS/"questions.jsonl"),
                holdout_ids_sha256=sha(HOLDOUT_IDS), train_ids=fit, calibration_ids=cal,
                seeds=list(previous.SEEDS), model_revision=revision, device="mps/float16",
                source_sha256={str(p.relative_to(ROOT)):sha(p) for p in source},
                versions={d:version(d) for d in ("torch","transformers","numpy","scipy","scikit-learn","math-verify")},
                training_sampling={"token_stride":16,"max_extra_newlines_per_trace":12},
                calibration_thresholds=stream_fit.GRID)


def training_depths(row):
    n = len(row["x"])
    depths = set(range(0,n,16))
    newlines = [i for i,v in enumerate(row["newline"]) if v and i not in depths]
    indices = np.linspace(0,len(newlines)-1,12,dtype=int) if len(newlines)>12 else range(len(newlines))
    depths.update(newlines[i] for i in indices)
    return sorted(depths)


@lru_cache(maxsize=4096)
def correct_value(answer,gold):
    final = "" if not answer else "\\boxed{"+answer+"}"
    grade = grade_answer(final,gold,"math")
    if grade.status=="unresolved_gold":
        raise ValueError("Math-Verify could not parse a registered development answer")
    return bool(grade.correct)


def prefix_files(bank, qid, seed):
    tag=hashlib.sha256(f"{qid}/{seed}".encode()).hexdigest()[:20]
    return bank/(tag+".npz"), bank/(tag+".json")


def validate_trace(row):
    x=np.asarray(row["x"])
    n=len(row["answer_ids"])
    if n==0 and x.shape==(0,):
        x=x.reshape(0,134)
        row["x"]=x
    if x.shape!=(n,134) or not np.isfinite(x).all() or len(row["pieces"])!=n or len(row["newline"])!=n or row["end_depth"]!=n:
        raise ValueError("Invalid causal feature, token or boundary dimensions")
    if not (0 <= n <= 512) or not row["ctx_ids"] or not isinstance(row["think_sha"],str):
        raise ValueError("Invalid reasoning context or answer depth")


def stored_trace(path, qid, seed, question, gold, binding, generate):
    if not path.exists():
        row=generate(question,seed)
        validate_trace(row)
        row=dict(row,problem_id=qid,seed=seed,binding=binding,full_correct=correct_value(row["full_answer"],gold))
        x=np.asarray(row.pop("x"),dtype=np.float64)
        tmp=path.with_name(path.name+".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f,x=x,metadata=np.asarray(json.dumps(row,allow_nan=False,ensure_ascii=False)))
        tmp.replace(path)
    with np.load(path,allow_pickle=False) as f:
        row=json.loads(str(f["metadata"]))
        row["x"]=f["x"].copy()
    if (row["problem_id"],row["seed"],row["binding"]) != (qid,seed,binding):
        raise ValueError("Stale development trajectory " + str(path))
    validate_trace(row)
    return row


def stored_probes(path,trace_path,row,depths,gold,probe):
    signature=sha(trace_path)
    book=(json.loads(path.read_text()) if path.exists() else
          dict(trace_sha256=signature,problem_id=row["problem_id"],seed=row["seed"],probes={}))
    if (book["trace_sha256"],book["problem_id"],book["seed"]) != (signature,row["problem_id"],row["seed"]):
        raise ValueError("Forced-exit bank does not match its frozen trajectory")
    row["probes"]=book["probes"]
    requested=sorted(set(depths(row)))
    # Calibration candidates depend on the model; preserve exactly the preplanned set.
    if set(row["probes"]) - {str(v) for v in requested}:
        raise ValueError("Stale probes outside the registered training/calibration plan")
    for p in row["probes"].values():
        if type(p["correct"]) is not bool or p["correct"]!=correct_value(p["answer"],gold):
            raise ValueError("Cached forced readout disagrees with its development grade")
    for t in requested:
        if not 0<=t<row["end_depth"]:
            raise ValueError("Probe depth is outside the answer stream")
        if str(t) in row["probes"]:
            continue
        answer=probe(row,t)
        if answer is not None and not isinstance(answer,str):
            raise ValueError("dev_probe must return an unboxed string or None")
        row["probes"][str(t)]=dict(answer=answer,correct=correct_value(answer,gold))
        atomic_bytes(path,encoded(book))
    if not path.exists():
        atomic_bytes(path,encoded(book))
    return row


def report(model, receipt):
    cal=model["calibration"]
    lines=["# MATH-500 development fit for the five answer-stream policies","",
           f"The fit used {len(model['training_ids'])} questions and {model['training_pairs']} question–seed pairs. "
           f"Threshold calibration used {len(model['calibration_ids'])} separate questions and {model['calibration_pairs']} pairs. "
           "Both splits used seeds 103303 and 103307 and excluded the 50 formal questions.","",
           f"The training bank contains {model['feature_rows']:,} causal states and {model['training_probe_rows']:,} "
           f"actually generated forced exits. Calibration required {receipt['calibration_probes']:,} further forced exits.", "",
           "Training probed every 16 answer tokens and up to 12 additional newline positions spread over each trace. "
           "Each forced answer and the full answer were graded against the pinned development gold with Math-Verify. "
           "TERMINATOR uses labels from the appearance of the eventual answer in the preceding text.", "",
           "| Policy | Empirical risk target | Harmful outcomes / denominator | Selected threshold | Calibration exits |",
           "| --- | ---: | ---: | ---: | ---: |"]
    for method in stream_fit.CALIBRATED:
        d=cal[method];c=d["selected"]
        lines.append(f"| {method} | {d['risk_limit']:.2f} | {c['harmful']} / {d['denominator']} | {c['threshold']:.2f} | {c['exits']} |")
    lines.extend(["","LYNX counts correct full answers changed to wrong among full-correct attempts. "
                  "Thought Calibration counts changed or invalid forced answers among all calibration attempts. "
                  "Both risk figures describe this small calibration set. A threshold of 1.01 disables early exits. "
                  "TERMINATOR uses 0.90, BELT uses a token price of 0.20 per 1,024 tokens, and OS-Pruner uses 0.80.", "",
                  "These are locally trained Qwen3-0.6B adaptations. The team's December 4 RTX results are separate experiments. "
                  "The JSON weights and receipt link each measurement to its trace, code, dataset and question split.", "",
                  f"Frozen model SHA-256: `{receipt['model_sha256']}`.", ""])
    return "\n".join(lines).encode()


def execute(directory, manifest, dev, gold, generate, probe):
    bank=directory/"bank"
    bank.mkdir(exist_ok=True)
    manifest_path=directory/"manifest.json"
    if not manifest_path.exists() and any(bank.iterdir()):
        raise ValueError("Unbound data already exists in the development bank")
    frozen_write(manifest_path,encoded(manifest))
    binding=sha(manifest_path)
    files={prefix_files(bank,q,s)[i] for q in dev for s in manifest["seeds"] for i in (0,1)}
    extras={p for p in bank.iterdir() if p.suffix in (".npz",".json")}-files
    if extras: raise ValueError(f"Unexpected bank files: {sorted(extras)}")
    target=directory.parent/"stream_models.json"
    receipt_path=directory/"FROZEN.json"
    if receipt_path.exists():
        receipt=json.loads(receipt_path.read_text())
        if receipt["manifest_sha256"]!=binding or receipt["model_sha256"]!=sha(target):
            raise ValueError("Frozen model or source manifest has changed")
        if set(receipt["bank_sha256"])!={str(p.relative_to(directory)) for p in files} or receipt["fit_heads_sha256"]!=sha(directory/"fit_heads.json"):
            raise ValueError("Frozen evidence coverage or fitted heads has changed")
        for name,digest in receipt["bank_sha256"].items():
            if sha(directory/name)!=digest: raise ValueError("Frozen development evidence differs: "+name)
        model=json.loads(target.read_text())
        frozen_write(directory/"TRAINING.md",report(model,receipt))
        return model
    banks={}
    model=None
    def cal_depths(row):
        decisions=stream_fit.stopping_candidates(model,row)
        n=row["end_depth"]
        return sorted({t for ds in decisions.values() for t in ds if t<n})
    for split,name in (("train_ids","training"),("calibration_ids","calibration")):
        rows=[]
        for qid in manifest[split]:
            for s in manifest["seeds"]:
                tr,pr=prefix_files(bank,qid,s)
                row=stored_trace(tr,qid,s,dev[qid],gold[qid],binding,generate)
                row=stored_probes(pr,tr,row,training_depths if name=="training" else cal_depths,gold[qid],probe)
                rows.append(row)
                print(f"{name} {len(rows)}/{len(manifest[split])*len(manifest['seeds'])}  {qid}  {s}  {len(row['probes'])} measured exits",flush=True)
        banks[name]=sum(len(r["probes"]) for r in rows)
        if name=="training":
            interim=directory/"fit_heads.json"
            evidence_hash=hashlib.sha256("".join(sha(prefix_files(bank,r["problem_id"],r["seed"])[i]) for r in rows for i in (0,1)).encode()).hexdigest()
            if interim.exists():
                stored=json.loads(interim.read_text())
                if stored["training_sha256"]!=evidence_hash: raise ValueError("Training evidence changed after fit")
                model=stored["model"]
            else:
                from threadpoolctl import threadpool_limits
                with threadpool_limits(limits=1):
                    model=stream_fit.fit_heads(rows)
                frozen_write(interim,encoded(dict(training_sha256=evidence_hash,model=model)))
        else:
            model=stream_fit.calibrate(model,rows)
    model["dev_manifest_sha256"]=binding
    frozen_write(target,encoded(model))
    receipt=dict(manifest_sha256=binding,model_sha256=sha(target),fit_heads_sha256=sha(directory/"fit_heads.json"),training_probes=banks["training"],
                 calibration_probes=banks["calibration"],
                 bank_sha256={str(p.relative_to(directory)):sha(p) for p in sorted(files)})
    frozen_write(receipt_path,encoded(receipt))
    frozen_write(directory/"TRAINING.md",report(model,receipt))
    return model


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
    import run_math500 as harness
    from voc_controller import Controller
    import torch
    from evaluation.zhuowei.paper_baselines import stream_online
    directory=STUDY/"dev"
    directory.mkdir(parents=True,exist_ok=True)
    dev,gold=questions()
    revision=harness.model_revision(str(previous.MODEL),None)
    if revision!=previous.MODEL_HASH: raise ValueError("Qwen weights differ from the comparison")
    manifest=registry(dev,stream_online,revision)
    ctl=None
    def controller():
        nonlocal ctl
        if ctl is None:
            if not torch.backends.mps.is_available(): raise RuntimeError("Development collection requires Apple MPS")
            ctl=Controller(str(previous.MODEL),str(previous.HARNESS/"controller/v68/model"),"token_first","mps",dtype="float16")
        return ctl
    with closing(harness.lock(directory/"collect")):
        model=execute(directory,manifest,dev,gold,
                      lambda q,s:stream_online.dev_trace(controller(),q,s),
                      lambda r,t:stream_online.dev_probe(controller(),r,t))
    print(f"Frozen {len(model['thresholds'])} local policies: {directory.parent/'stream_models.json'}",flush=True)


if __name__=="__main__":
    main()
