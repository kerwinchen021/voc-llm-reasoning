"""Improve the short terminal adapter with paired correct and incorrect observed finals."""

import json
from pathlib import Path
from shutil import copy2
import sys
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from short_finalizer_adapter import DEVELOPMENT, MATHBENCH, question_group, read, registered_cohort, write
from voc_baseline.grading import extract_answer, grade_answer
import portable_voc


SEED = 103631
UPDATES = 96
LEARNING_RATE = 1e-5


def pairs(root, stage, dest):
    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    chat_end, = tokenizer.encode("<|im_end|>", add_special_tokens=False).ids
    sft = read(stage/"TRAINING_DATA_AUDIT.json")
    positives = {}
    for split in ("train", "valid"):
        path = stage/(split+".json")
        assert portable_voc.hash_file(path)==sft["splits"][split]["sha256"]
        for row in read(path):
            positives[row["problem_id"]]=(split,row)
    evaluation, cohort = registered_cohort(DEVELOPMENT)
    assert portable_voc.hash_file(evaluation)==sft["disjoint_from"][evaluation.name]
    assert not set(cohort)&set(positives)

    locations = (
        (Path("outputs/stochastic-mmlupro-numeric-math-v1-metal"), portable_voc.MATH),
        (root/"outputs"/"stochastic-mmlupro-numeric-cross-subject-v1-metal", portable_voc.CROSS),
        (root/"mathbench-v60-confirmation", MATHBENCH),
    )
    negative = {}
    for folder, registration in locations:
        proof = folder/"AUDIT.json"
        assert portable_voc.hash_file(proof)==sft["training_sources"][folder.name]["audit"]
        audit = read(proof)
        _, problems = registered_cohort(registration)
        recorded = audit.get("batch_hashes",audit.get("batches",{}))
        for name, digest in sorted(recorded.items()):
            path = folder/"batches"/Path(name).name
            assert portable_voc.hash_file(path)==digest
            batch = read(path)
            for arm, records in batch["arms"].items():
                for pid, row in zip(batch["ids"],records["rows"],strict=True):
                    if pid not in positives:
                        continue
                    assert (pid,batch["seed"])==(row["problem_id"],row["seed"])
                    _, short = positives[pid]
                    observed = row.get("raw") or row
                    answer = observed.get("answer")
                    if not answer or answer["finish_reason"]=="length":
                        continue
                    text = answer["text"]
                    if not extract_answer(text) or "\\boxed{" not in text:
                        continue
                    problem = problems[pid]
                    assert short["group"]==question_group(problem["question"])
                    if grade_answer(text,problem["answer"],problem["grader"]).correct:
                        continue
                    emitted = answer["token_ids"]
                    if not 5<=len(emitted)<=max(288,short["output_tokens"]):
                        continue
                    if tokenizer.decode(emitted[-1:],skip_special_tokens=True):
                        emitted=emitted+[chat_end]
                    if short["offset"]+len(emitted)>sft["max_sequence"]:
                        continue
                    difference=abs(short["output_tokens"]-len(emitted))
                    if pid not in negative or difference<negative[pid][0]:
                        negative[pid]=(difference,emitted,folder.name,Path(name).name,arm,batch["seed"])
    selection={"train":[],"valid":[]}
    for pid, (difference, bad, source, batch, arm, seed) in sorted(negative.items()):
        split, row=positives[pid]
        selection[split].append({
            "id":pid,"prefix":row["ids"][:row["offset"]],"preferred":row["ids"][row["offset"]:],
            "rejected":bad,"length_difference":difference,"rejected_source":source,"rejected_batch":batch,
            "rejected_arm":arm,"rejected_seed":seed,
        })
    assert len(selection["train"])>=60 and len(selection["valid"])>=10
    for name, entries in selection.items():
        write(dest/(name+".json"),entries)
    record={
        "predecessor":portable_voc.hash_file(stage/"TRAINING_AUDIT.json"),
        "code":portable_voc.hash_file(Path(__file__)),
        "fits":{
            split:{"count":len(items),"sha256":portable_voc.hash_file(dest/(split+".json")),
                   "median_paired_length_gap":float(np.median([row["length_difference"] for row in items]))}
            for split,items in selection.items()
        },
        "scope":"Pair an exact regraded correct terminal trace with a complete incorrect trace on the same "
                "question. Use the nearest-length rejection from the three previously exposed sources, "
                "keep frozen question-group partitions, and mask the common terminal prefix.",
    }
    write(dest/"DATA_AUDIT.json",record)
    print(json.dumps(record,indent=2))


def train(stage, dest):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.utils import load_adapters
    from mlx_lm.utils import load

    receipt=read(dest/"DATA_AUDIT.json")
    assert receipt["code"]==portable_voc.hash_file(Path(__file__))
    predecessor=read(stage/"TRAINING_AUDIT.json")
    assert portable_voc.hash_file(stage/"adapter"/"adapters.safetensors")==predecessor["final_adapter_sha256"]
    assert portable_voc.hash_file(portable_voc.MODEL)==predecessor["base_model_sha256"]
    for split,record in receipt["fits"].items():
        assert portable_voc.hash_file(dest/(split+".json"))==record["sha256"]
    training=read(dest/"train.json")
    evaluation=read(dest/"valid.json")
    start=perf_counter()
    model,_=load(str(portable_voc.MODEL.parent))
    model.set_dtype(mx.float16)
    model.freeze()
    load_adapters(model,str(stage/"adapter"))
    allowed=dict(tree_flatten(model.trainable_parameters()))
    assert allowed and all("lora_a" in key or "lora_b" in key for key in allowed)
    mx.eval(model.parameters())
    optimizer=optim.Adam(learning_rate=LEARNING_RATE)

    def packed(row):
        prefix=row["prefix"]
        pos,neg=row["preferred"],row["rejected"]
        width=max(len(pos),len(neg))+len(prefix)
        seq=[prefix+suffix+[0]*(width-len(prefix)-len(suffix)) for suffix in (pos,neg)]
        indices=[len(prefix)-1+i for suffix in (pos,neg) for i in range(len(suffix))]
        sample=[0]*len(pos)+[1]*len(neg)
        return mx.array(seq)[:,:-1],mx.array(sample),mx.array(indices),mx.array(pos+neg),len(pos)

    def loss(network, inputs, examples, indices, observed, positives):
        hidden=network.model(inputs)[examples,indices]
        head=network.model.embed_tokens.as_linear if network.args.tie_word_embeddings else network.lm_head
        neg_log=nn.losses.cross_entropy(head(hidden).astype(mx.float32),observed,reduction="none")
        good=neg_log[:positives].mean()
        bad=neg_log[positives:].mean()
        value=good+.5*mx.logaddexp(0.,good-bad+.2)
        return value

    val=[]
    def confidence(index):
        model.eval()
        values=[float(loss(model,*packed(row)).item()) for row in evaluation[:16]]
        val.append({"step":index,"objective":float(np.mean(values))})
        print(json.dumps(val[-1]),flush=True)
        model.train()

    save=dest/"adapter"
    save.mkdir(exist_ok=True)
    assert not (save/"adapters.safetensors").exists()
    copy2(stage/"adapter"/"adapter_config.json",save/"adapter_config.json")
    mx.random.seed(SEED)
    generator=np.random.default_rng(SEED)
    calc=nn.value_and_grad(model,loss)
    confidence(0)
    for step, index in enumerate(generator.permutation(len(training))[:UPDATES],1):
        value, gradient=calc(model,*packed(training[index]))
        optimizer.update(model,gradient)
        mx.eval(model.parameters(),optimizer.state,value)
        if step%8==0:
            print(json.dumps({"step":step,"loss":float(value.item())}),flush=True)
    confidence(step)
    check=save/"adapters.safetensors"
    mx.save_safetensors(str(check),dict(tree_flatten(model.trainable_parameters())))
    write(dest/"TRAINING_AUDIT.json", {
        "wall_seconds":perf_counter()-start,"optimizer_steps":step,"learning_rate":LEARNING_RATE,
        "data_sha256":receipt["fits"]["train"]["sha256"],"base_model_sha256":predecessor["base_model_sha256"],
        "initial_adapter_sha256":predecessor["final_adapter_sha256"],
        "final_adapter_sha256":portable_voc.hash_file(check),"validation_objective":val,
    })


if __name__=="__main__":
    action, directory = sys.argv[1:]
    root = Path(directory)
    stage = root/"mmlupro-short-finalizer-adapter-development"
    out = root/"mmlupro-short-finalizer-preference-development"
    out.mkdir(exist_ok=True)
    if action=="prepare":
        pairs(root, stage, out)
    elif action=="train":
        train(stage, out)
    else:
        raise ValueError(action)
