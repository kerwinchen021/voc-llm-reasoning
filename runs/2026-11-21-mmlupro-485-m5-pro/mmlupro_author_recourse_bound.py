"""Find the least additional generation that could meet the development gate."""

from collections import defaultdict
import json
from pathlib import Path
import sys

from mmlupro_author_cap_development import NAME as PRIMARY
from mmlupro_author_verification_development import NAME as RECOURSE
from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_v60_submitted_audit import read
import portable_voc


def cheapest(repairs,budget,needed):
    pool = sorted((min(actions,key=lambda item:(item[0],item[1],item[2]))
                   for actions in repairs.values() if actions))
    used = attainable = 0
    for generation,_,_ in pool:
        if used + generation > budget:
            break
        attainable += 1
        used += generation
    minimum = None if len(pool)<needed else sum(action[0] for action in pool[:needed])
    return dict(repairable=len(pool),attainable=attainable,min_generated_to_gate=minimum,
                passes=minimum is not None and minimum<=budget)


def assess(root):
    first_dir,second_dir = (root/name for name in (PRIMARY,RECOURSE))
    first_file,second_file = (folder/"AUDIT.json" for folder in (first_dir,second_dir))
    first,second = read(first_file),read(second_file)
    assert second["binding"]["parent_sha256"] == portable_voc.hash_file(first_file)
    assert first["independent"] is False and second["independent"] is False
    repairs = defaultdict(dict)
    truncated = defaultdict(set)
    for name,digest in first["batches"].items():
        data = checked_receipt(first_dir/"batches"/name,digest)
        seed = str(data["seed"])
        base = data["arms"]["native432"]["rows"]
        original = data["arms"]["original70"]["rows"]
        for key,primary,baseline in zip(data["ids"],base,original,strict=True):
            assert (primary["id"],baseline["problem_id"]) == (key,key)
            assert key not in repairs[seed]
            repairs[seed][key] = []
            if primary["executed_path"] == "native_replacement_432" and primary["raw_readout"] is not None:
                truncated[seed].add(key)
            if not primary["correct"] and baseline["correct"]:
                repairs[seed][key].append((baseline["output_tokens"],baseline["input_tokens_submitted"],"original70"))
        if name in second["batches"]:
            trial = checked_receipt(second_dir/"batches"/name,second["batches"][name])
            assert (trial["seed"],trial["source"]) == (data["seed"],digest)
            first_by_id = {row["id"]:row for row in base}
            for arm,(records,_) in trial["arms"].items():
                for key,choice in zip(trial["ids"],records,strict=True):
                    assert key in truncated[seed]
                    if not first_by_id[key]["correct"] and choice["correct"]:
                        repairs[seed][key].append((choice["generated"],choice["submitted"],arm))
    result = {}
    for seed,rows in first["by_seed"].items():
        old,new = rows["original70"],rows["native432"]
        headroom = old["generated"]//2-new["generated"]
        need = max(0,old["correct"]+(old["n"]+999)//1000-new["correct"])
        assert len(repairs[seed]) == old["n"]
        exact = {key:repairs[seed][key] for key in truncated[seed]}
        short = {key:[item for item in actions if item[2]!="original70"] for key,actions in exact.items()}
        result[seed] = dict(needed=need,generation_headroom=headroom,
            short_actions_at_truncation=cheapest(short,headroom,need),
            all_actions_at_truncation=cheapest(exact,headroom,need),
            all_actions_on_any_row=cheapest(repairs[seed],headroom,need))
    output = root/"mmlu-author-dev-recourse-bound"
    output.mkdir(exist_ok=True)
    report = dict(first_sha256=portable_voc.hash_file(first_file),second_sha256=portable_voc.hash_file(second_file),
                  source_sha256=portable_voc.hash_file(Path(__file__)),model_run=False,by_seed=result,
                  scope="Hindsight budget bound on development data. The simulated oracle may see correctness "
                        "before paying for a second action. A full Original70 rerun pays all of its measured "
                        "generation on top of the already paid first action.")
    path = output/"AUDIT.json"
    stage = path.with_suffix(".next")
    stage.write_text(json.dumps(report,indent=2)+"\n")
    stage.replace(path)
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    assess(Path(sys.argv[1]).resolve())
