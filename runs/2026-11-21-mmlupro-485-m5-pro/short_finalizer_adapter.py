"""Train a compact terminal decoder from regraded, observed numeric answers."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from tokenizers import Tokenizer

from mathbench_v60_confirmation import REG as MATHBENCH
from mmlupro_route_confirmation import REG as DEVELOPMENT
import portable_voc
from voc_baseline.grading import extract_answer, grade_answer


MAX_ANSWER = 288
MAX_SEQUENCE = 1152
TRAIN_SEED = 103583


def question_group(text):
    stem = text.split(" Answer choices are ", 1)[0].split(" Available choices: ", 1)[0]
    stem = re.sub(r"(?<!\w)[+\-]?\d+(?:\.\d+)?", " number ", stem.casefold())
    return re.sub(r"[^a-z]+", " ", stem).strip()


def read(path):
    return json.loads(path.read_text())


def write(path, content):
    scratch = path.with_suffix(".next")
    scratch.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n")
    scratch.replace(path)


def registered_cohort(registration):
    run = read(registration.with_name("run.json"))
    dataset = registration.with_name(run["data"]["path"])
    return dataset, {
        row["id"]: row for row in map(json.loads, dataset.read_text().splitlines())
    }


def preparation(root, out):
    targets = root / "outputs" / "stochastic-mmlupro-numeric-cross-subject-v1-metal"
    sources = (
        (Path("outputs/stochastic-mmlupro-numeric-math-v1-metal"), portable_voc.MATH),
        (targets, portable_voc.CROSS),
        (root / "mathbench-v60-confirmation", MATHBENCH),
    )
    dev, evaluation = registered_cohort(DEVELOPMENT)
    reserved = portable_voc.PROJECT / "mmlupro-common-unit-choices-v1" / "cohort847.jsonl"
    protected = [*evaluation.values(), *map(json.loads, reserved.read_text().splitlines())]
    assert len(protected) == len({row["id"] for row in protected}) == 1324
    protected_ids = {row["id"] for row in protected}
    protected_groups = {question_group(row["question"]) for row in protected}
    tokenizer_path = portable_voc.MODEL.with_name("tokenizer.json")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    close_think = encode("\n</think>\n\n")
    after_think = encode("\n\n")
    think, = encode("</think>")
    allowed_end = set(read(portable_voc.MODEL.with_name("generation_config.json"))["eos_token_id"])
    chat_end, = encode("<|im_end|>")
    assert chat_end in allowed_end
    accepted = {}
    sources_proof = {}
    for folder, registration in sources:
        checksum = portable_voc.hash_file(registration)
        portable_voc.verify_inputs(registration, checksum)
        cohort, problems = registered_cohort(registration)
        audit = read(folder / "AUDIT.json")
        hashes = audit.get("batch_hashes", audit.get("batches", {}))
        hashes = {Path(k).name: v for k, v in hashes.items()}
        assert hashes and len(hashes) == len(list((folder / "batches").glob("*.json")))
        sources_proof[folder.name] = {
            "registration": checksum, "cohort": portable_voc.hash_file(cohort),
            "audit": portable_voc.hash_file(folder / "AUDIT.json"),
        }
        for filename, expected in sorted(hashes.items()):
            path = folder / "batches" / filename
            assert portable_voc.hash_file(path) == expected
            batch = read(path)
            for arm, records in batch["arms"].items():
                for pid, row in zip(batch["ids"], records["rows"], strict=True):
                    assert (row["problem_id"], row["seed"]) == (pid, batch["seed"])
                    problem = problems[pid]
                    group = question_group(problem["question"])
                    if not group or group in protected_groups or pid in protected_ids:
                        continue
                    observed = row.get("raw") or row
                    answer = observed.get("answer")
                    state = row.get("original_state") or row.get("state")
                    if not answer or not state or answer["finish_reason"] == "length":
                        continue
                    traced = answer["token_ids"]
                    surface = extract_answer(answer["text"])
                    if not surface or not grade_answer(answer["text"], problem["answer"], problem["grader"]).correct:
                        continue
                    if "\\boxed{" not in answer["text"] or not 3 <= len(traced) <= MAX_ANSWER:
                        continue
                    native = state["reasoning"][:64]
                    if native and native[-1] in allowed_end:
                        continue
                    prompt = state["prompt"] + native + (after_think if native and native[-1]==think else close_think)
                    output = traced if traced[-1] in allowed_end else traced + [chat_end]
                    if len(prompt) + len(output) > MAX_SEQUENCE:
                        continue
                    candidate = {
                        "group": group, "problem_id": pid, "source": folder.name,
                        "arm": arm, "seed": batch["seed"], "batch": filename,
                        "ids": prompt + output, "offset": len(prompt), "output_tokens": len(output),
                    }
                    prior = accepted.get(group)
                    if prior is None or candidate["output_tokens"] < prior["output_tokens"]:
                        accepted[group] = candidate
    sets = {"train": [], "valid": []}
    for group, item in sorted(accepted.items()):
        fold = sha256(f"short-finalizer-v1|{group}".encode()).digest()[0] % 8
        sets["valid" if fold==0 else "train"].append(item)
    assert len(sets["train"]) >= 200 and len(sets["valid"]) >= 24
    assert not {row["group"] for row in sets["train"]} & {row["group"] for row in sets["valid"]}
    for name, records in sets.items():
        write(out / (name + ".json"), records)
    report = {
        "code_sha256": portable_voc.hash_file(Path(__file__)),
        "model": portable_voc.REPO, "model_revision": portable_voc.REVISION,
        "model_sha256": portable_voc.MODEL_SHA, "tokenizer_sha256": portable_voc.hash_file(tokenizer_path),
        "training_sources": sources_proof,
        "distinct": len(accepted), "protected_groups": len(protected_groups),
        "disjoint_from": {dev.name: portable_voc.hash_file(dev), reserved.name: portable_voc.hash_file(reserved)},
        "max_sequence": MAX_SEQUENCE, "max_teacher_answer_tokens": MAX_ANSWER,
        "protocol": "Train on observed final answers regraded correct from three exposed panels. "
                    "For each number-masked question group keep the shortest legal trace. Mask the "
                    "prompt, first 64 archived native reasoning tokens and phase transition. The "
                    "600/485/257 source audit hashes determine all material. No 477 or 847 completions enter training.",
        "splits": {
            key: {"count": len(rows), "sources": dict(Counter(r["source"] for r in rows)),
                  "median_answer_tokens": float(np.median([r["output_tokens"] for r in rows])),
                  "sha256": portable_voc.hash_file(out/(key+".json"))}
            for key, rows in sets.items()
        },
    }
    write(out/"TRAINING_DATA_AUDIT.json", report)
    print(json.dumps(report,indent=2),flush=True)


class TraceDataset(list):
    def process(self, row):
        return row["ids"], row["offset"]


def train(out):
    import mlx.core as mx
    from mlx_lm.lora import CONFIG_DEFAULTS, train_model
    from mlx_lm.utils import load

    tape = read(out/"TRAINING_DATA_AUDIT.json")
    assert tape["code_sha256"] == portable_voc.hash_file(Path(__file__))
    assert portable_voc.hash_file(portable_voc.MODEL) == tape["model_sha256"]
    for name, data in tape["splits"].items():
        assert portable_voc.hash_file(out/(name+".json")) == data["sha256"]
    adapter = out/"adapter"
    if (adapter/"adapters.safetensors").is_file():
        raise FileExistsError(adapter/"adapters.safetensors")
    args = SimpleNamespace(**{
        **CONFIG_DEFAULTS,
        "model": str(portable_voc.MODEL.parent.resolve()), "data": str(out),
        "adapter_path": str(adapter), "seed": TRAIN_SEED,
        "fine_tune_type": "lora", "num_layers": 12, "batch_size": 2,
        "iters": 160, "val_batches": 12, "learning_rate": 3e-5,
        "max_seq_length": MAX_SEQUENCE, "grad_checkpoint": True,
        "steps_per_report": 10, "steps_per_eval": 40, "save_every": 40,
        "lora_parameters": {"rank": 8, "dropout": 0.0, "scale": 12.0},
        "mask_prompt": True,
    })
    write(out/"TRAINING_PLAN.json", vars(args))
    np.random.seed(TRAIN_SEED)
    start = perf_counter()
    model, _ = load(args.model)
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    train_model(args, model, TraceDataset(read(out/"train.json")), TraceDataset(read(out/"valid.json")))
    write(out/"TRAINING_AUDIT.json", {
        "wall_seconds": perf_counter()-start, "training_updates": args.iters,
        "base_model_sha256": tape["model_sha256"], "training_data_sha256": tape["splits"]["train"]["sha256"],
        "final_adapter_sha256": portable_voc.hash_file(adapter/"adapters.safetensors"),
        "checkpoint_sha256": {p.name:portable_voc.hash_file(p) for p in sorted(adapter.glob("*.safetensors"))},
    })


if __name__ == "__main__":
    command, work_root = sys.argv[1:]
    base = Path(work_root)
    destination = base/"mmlupro-short-finalizer-adapter-development"
    destination.mkdir(exist_ok=True)
    if command=="prepare":
        preparation(base,destination)
    elif command=="train":
        train(destination)
    else:
        raise ValueError(f"Unknown command: {command}")
