"""Exercise the packaged Torch short solve and fusion on the three archived trigger cases."""

from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run(package, snapshot, study):
    sys.path.insert(0,str(package))

    import torch
    from tokenizers import Tokenizer
    from mmlupro_blind_fusion_decision import BlindFusion
    from mmlupro_blind_fusion_live import short_solve, scorer_for
    from mmlupro_fusion_replication_portable import load_package
    from mmlupro_option_rank_transfer import target_cases
    from stochastic_voc import short_path
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger
    from torch_voc_backend import TorchVoCBackend
    from voc_baseline.config import DataConfig, ModelConfig
    from voc_baseline.data import load_problems

    torch.set_num_threads(2)
    prepared, registration, _, files = load_package(package,snapshot)
    q, _, sampling, _, binding = prepared
    rule = BlindFusion(read(registration))
    fixture_file = study/"mmlu-author-dev-blind-fusion-cross-source"/"AUDIT.json"
    evidence_file = study/"mmlupro-blind-option-vectors"/"AUDIT.json"
    expected = read(fixture_file)["experiments"]["112"]["target_picks"]
    observed = read(evidence_file)["cases"]
    tokenizer = Tokenizer.from_file(str(snapshot/"tokenizer.json"))
    traits, _, _ = target_cases(study,tokenizer)
    triggers = {f'{row["id"]}/{row["seed"]}':row for row in traits
                if expected[f'{row["id"]}/{row["seed"]}']["action"] == "112"}
    assert len(triggers) == 3
    roster = study/"mmlu-author-dev-cap432-live"/"cohort.jsonl"
    loaded, _ = load_problems(DataConfig(source="jsonl", split="train", partition="all", limit=None, path=str(roster)))
    bank = {problem.id:problem for problem in loaded}
    backend = TorchVoCBackend(ModelConfig(id=str(snapshot),revision=binding["revision"],device="cpu",
                              dtype="float16",local_files_only=True),sampling)
    before = perf_counter()
    meter = RequestLedger(backend)
    specs = [(bank[row["id"]],row["seed"]) for row in triggers.values()]
    answers = short_solve(meter,scorer_for(backend),short_path,specs)
    records = {}
    for (key,row),answer in zip(triggers.items(),answers,strict=True):
        archived = observed[key]
        profile = archived["profiles"]["112"]
        traits, _, gate = rule.first(archived["options"],row["score"],row["count"])
        assert gate
        picked = rule.after_short(row["score"],traits,answer)
        assert answer["draft_generated"] <= 112
        assert answer["draft_submitted"] == archived["draft"]["112"]["draft_submitted"]
        if answer["scores"] is not None:
            count = row["count"][answer["choice"]]
            assert answer["generated"] == count and answer["submitted"] >= answer["draft_submitted"]
        records[key] = dict(choice=answer["choice"], archived_choice=profile["choice"],
                            generated=answer["generated"]+answer["draft_generated"],
                            submitted=answer["submitted"]+answer["draft_submitted"],
                            fused=picked, archived_fused=expected[key]["option"],
                            archived_generated=expected[key]["output"],archived_submitted=expected[key]["input"],
                            score_max_abs_delta=None if answer["scores"] is None or profile["scores"] is None
                            else max(abs(a-b) for a,b in zip(answer["scores"],profile["scores"],strict=True)))
    assert meter.calls == len(records)
    assert meter.generated == sum(answer["draft_generated"] for answer in answers)
    assert meter.submitted == sum(answer["draft_submitted"] for answer in answers)
    package_zip = study/"cuda-blind-fusion-transport"/"panfeng-cuda-fusion-replication.zip"
    report = dict(scope="Isolated CPU Torch validation of the three archived 112-token trigger cases. "
                        "The first option vector is the archived Metal vector. No full-policy CUDA or "
                        "independent benchmark is evaluated.", package_sha256=digest(package_zip),
                  registration_sha256=digest(registration), sources={file.name:digest(file)
                      for file in [fixture_file,roster]}, prior_vectors_sha256=digest(evidence_file),
                  package_artifacts=files, model_sha256=binding["files"]["model.safetensors"],
                  q_sha256=q.sha256, rows=records, generated=meter.generated, submitted=meter.submitted,
                  wall_seconds=perf_counter()-before, cuda_run=False, independent=False, errors=0)
    output = package_zip.with_name("TORCH_CPU_BRANCH_CHECK.json")
    pending = output.with_suffix(".next")
    pending.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    pending.replace(output)
    print(json.dumps(dict(cases=len(records),choices_matched=sum(row["choice"]==row["archived_choice"] for row in records.values()),
                          fused_matched=sum(row["fused"]==row["archived_fused"] for row in records.values()),
                          seconds=report["wall_seconds"])))


if __name__ == "__main__":
    run(*(Path(value).resolve() for value in sys.argv[1:]))
