"""Validate and batch the sealed fresh panels without starting a reasoner."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys
from types import SimpleNamespace

from mmlupro_route_confirmation import BATCH, REG, SEEDS, options
import portable_voc
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
from voc_baseline.grading import grade_answer, numeric_value
from voc_baseline.inference import HFBackend


NAME = "mmlupro-fresh-panel-preflight"
ARMS = ("original70","candidate")
PANELS = (
    ("mmlu-original-fresh-numeric-v1",179,"a9d3d1f087410f13bed1f6954abc01720736e017f1d03338a189963ecc7f8b1c","cross_subject"),
    ("tabmwp-fresh-numeric-v1",223,"c631235e08abe2e6f41a4fea451e7214667470564768f3ac0ed6ed410ad7f237","transfer"),
    ("mmlupro-fresh-numeric-v2",4,"c4f47eccd7d38c8aae945fdec173136d48ef089c6f97ee747dab450b58f1141e","diagnostic"),
)


def batch_plan(name, records):
    """Keep every batch within a reporting stratum and balance the order for each seed."""
    strata = defaultdict(list)
    for index,row in enumerate(records):
        strata[row.get("representation","scalar")].append(index)
    schedule = []
    for kind,indices in sorted(strata.items()):
        groups = [indices[start:start+BATCH] for start in range(0,len(indices),BATCH)]
        orders = {}
        for seed in SEEDS:
            key = sha256(f"voc-fresh-pair-order-v1|{name}|{kind}|{seed}".encode()).digest()
            values = [i%2 for i in range(len(groups))]
            rng = Random(key)
            if rng.randrange(2):
                values = [1-value for value in values]
            rng.shuffle(values)
            assert abs(values.count(0)-values.count(1))<=1
            orders[seed] = values
        for i,rows in enumerate(groups):
            first = {seed:order[i] for seed,order in orders.items()}
            schedule.append(dict(batch=len(schedule),stratum=kind,offsets=rows,
                order_by_seed={seed:[ARMS[index],ARMS[1-index]] for seed,index in first.items()}))
    assert sorted(i for group in schedule for i in group["offsets"])==list(range(len(records)))
    return schedule


def registered_ids(path):
    ids = json.loads(path.read_text())["ids"]
    assert len(ids)==len(set(ids))
    return set(ids)


def panel_preflight(root, panel, encoder, seen):
    name,n,seal,role = panel
    folder = root/name
    cohort = folder/f"cohort{n}.jsonl"
    exposure_path = folder/"EXPOSURE_AUDIT.json"
    audit = json.loads(exposure_path.read_text())
    assert audit["questions"]==n and audit["name"]==name
    assert audit["split"]=="test" and audit["model_run"] is False
    assert portable_voc.hash_file(cohort)==audit["cohort_sha256"]==seal
    rows = list(map(json.loads,cohort.read_text().splitlines()))
    assert len(rows)==n and len({row["id"] for row in rows})==n
    config = DataConfig(source="jsonl",split="test",partition="all",limit=None,
                        path=str(cohort),revision=audit["revision"])
    bank,metadata = load_problems(config)
    indexed = {problem.id:problem for problem in bank}
    assert len(indexed)==n and metadata["sha256"]==seal and seen.isdisjoint(indexed)
    seen.update(indexed)
    choices_checked = distractors_rejected = 0
    lengths = []
    for row in rows:
        problem = indexed[row["id"]]
        assert problem.question==row["question"] and problem.answer==row["answer"]
        assert problem.grader==row["grader"]=="numeric_v2" and row["source_split"]=="test"
        offered = options(problem.question)
        gold = numeric_value(problem.answer)
        selected = [numeric_value(value)==gold for value in offered]
        assert len(set(map(numeric_value,offered)))==len(row["author_options"])==len(offered)
        assert sum(selected)==1
        grades = [grade_answer(r"\boxed{"+value+"}",problem.answer,problem.grader).correct for value in offered]
        assert grades==selected, f"Displayed choices disagree with the production grader in {name}."
        choices_checked += len(grades)
        distractors_rejected += len(grades)-1
        generated_prompt = HFBackend.prepare(encoder,problem.question)
        assert 0<len(generated_prompt)<8192 and all(type(token) is int for token in generated_prompt)
        lengths.append(len(generated_prompt))
    schedule = batch_plan(name,rows)
    representations = Counter(row.get("representation","scalar") for row in rows)
    assert representations==audit.get("representations",{"scalar":n})
    return dict(role=role,questions=n,cohort=str(cohort.relative_to(root)),cohort_sha256=seal,
        exposure_sha256=portable_voc.hash_file(exposure_path),revision=audit["revision"],
        representations=representations,displayed_options_checked=choices_checked,distractors_rejected=distractors_rejected,
        prompt_tokens=dict(minimum=min(lengths),maximum=max(lengths)),
        batches_per_seed=len(schedule),paired_batches=len(schedule)*len(SEEDS),
        states=n*len(SEEDS),arm_outputs=n*len(SEEDS)*len(ARMS),schedule=schedule)


def run(root):
    from mlx_lm.utils import load_tokenizer

    historic = (portable_voc.CROSS,REG,root/"mmlupro-cap512-independent-847"/"REGISTRATION.json")
    sources = {str(path):portable_voc.hash_file(path) for path in historic}
    seen = set().union(*(registered_ids(path) for path in historic))
    vocab = portable_voc.MODEL.with_name("tokenizer.json")
    settings = portable_voc.MODEL.with_name("tokenizer_config.json")
    model_config = portable_voc.MODEL.with_name("config.json")
    assert vocab.is_file()
    tokenizer = load_tokenizer(vocab.parent,eos_token_ids=json.loads(model_config.read_text()).get("eos_token_id"))
    q_path = portable_voc.source_path(json.loads(REG.read_text())["original"]["path"])
    q_metadata = json.loads(q_path.read_text())["collection_manifest"]["model"]
    chat_template = sha256(tokenizer.chat_template.encode()).hexdigest()
    assert portable_voc.hash_file(q_path)==portable_voc.Q_SHA and chat_template==q_metadata["chat_template_sha256"]
    encoder = SimpleNamespace(tokenizer=tokenizer,encode=lambda text:tokenizer.encode(text,add_special_tokens=False))
    results = {spec[0]:panel_preflight(root,spec,encoder,seen) for spec in PANELS}
    report = dict(schema=1,model_run=False,seeds=SEEDS,arms=ARMS,batch_size=BATCH,
        accuracy_delta_min_pp=.10,generated_saving_min_pct=50,
        primary_comparisons=["mmlu-original-fresh-numeric-v1","tabmwp-fresh-numeric-v1"],
        source_registration_sha256=sources,tokenizer_sha256=portable_voc.hash_file(vocab),
        tokenizer_config_sha256=portable_voc.hash_file(settings),
        model_config_sha256=portable_voc.hash_file(model_config),
        original70_sha256=portable_voc.Q_SHA,chat_template_sha256=chat_template,
        runner_sha256=portable_voc.hash_file(Path(__file__)),panels=results,
        scope="CPU-only data, production grader, chat-template and paired-batch preflight. "
        "No reasoner weights or candidate are loaded. Real inference requires a later preregistration "
        "that binds the frozen candidate, baseline, model and complete cost/timing protocol. "
        "Report each panel and seed separately. TabMWP clock and duration batches stay separate "
        "for stratum reporting. The four-question MMLU-Pro panel is diagnostic only.")
    path = root/NAME
    path.mkdir(exist_ok=True)
    pending = path/"PANEL_PLAN.next"
    pending.write_text(json.dumps(report,indent=2)+"\n")
    pending.replace(path/"PANEL_PLAN.json")
    print(json.dumps({name:{k:v for k,v in value.items() if k in
                      {"questions","displayed_options_checked","representations","paired_batches","states","prompt_tokens"}}
                      for name,value in results.items()},indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
