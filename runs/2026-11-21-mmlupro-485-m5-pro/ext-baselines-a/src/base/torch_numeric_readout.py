"""Shared-prefix numeric scoring for PyTorch, with a pinned-model preflight."""

import argparse
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace


def token_scores(backend, prompt, option_ids):
    """Use one prefill and score the option suffixes against forks of its cache."""
    torch, model = backend.torch, backend.model
    dims = [len(option) for option in option_ids]
    if not prompt or len(dims) < 2 or not all(dims):
        raise ValueError("Scoring requires a prompt and at least two nonempty options.")

    ids = lambda values: torch.tensor(values, dtype=torch.long, device=backend.device)
    head = model.get_output_embeddings()
    prefill = model.model(input_ids=ids([prompt]), use_cache=True)
    prefix_logits = head(prefill.last_hidden_state[0,-1]).float()
    first = ids([option[0] for option in option_ids])
    total = prefix_logits.log_softmax(dim=-1)[first]
    width = max(dims)-1
    if width:
        cache = prefill.past_key_values
        cache.batch_repeat_interleave(len(option_ids))
        suffix_ids = [option[:-1] + [0]*(width-len(option)+1) for option in option_ids]
        hidden = model.model(input_ids=ids(suffix_ids), use_cache=True,
                             past_key_values=cache).last_hidden_state
        rows, columns, targets = [], [], []
        for row,option in enumerate(option_ids):
            for col,token in enumerate(option[1:]):
                rows.append(row)
                columns.append(col)
                targets.append(token)
        suffix_logits = head(hidden[ids(rows),ids(columns)]).float().log_softmax(dim=-1)
        token_log_probs = suffix_logits[ids(list(range(len(targets)))),ids(targets)]
        offset = 0
        for row,length in enumerate(dims):
            end = offset+length-1
            total[row] += token_log_probs[offset:end].sum()
            offset = end
    return (total / ids(dims)).tolist()


def score_letter_batch(backend, cases):
    output = []
    with backend.torch.inference_mode():
        for prompt, option_ids, values, paid in cases:
            if len(option_ids) != len(values):
                raise ValueError("Numeric options and their token sequences disagree.")
            scores = token_scores(backend,prompt,option_ids)
            best,second = sorted(range(len(scores)),key=scores.__getitem__,reverse=True)[:2]
            output.append((values[best],scores[best]-scores[second],paid+len(option_ids[best])))
    return output


def verify_against_teacher_forcing(torch, transformers):
    """Check full unshared scoring against the shared cache on a tiny random Qwen3."""
    config = transformers.Qwen3Config(vocab_size=97,hidden_size=32,intermediate_size=64,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
        max_position_embeddings=64,tie_word_embeddings=True)
    torch.manual_seed(347)
    model = transformers.Qwen3ForCausalLM(config).eval()
    backend = SimpleNamespace(model=model,torch=torch,device="cpu")
    max_error = 0.
    with torch.inference_mode():
        prompt = [5,7,8,20]
        for choices in ([[5],[6],[7]], [[5,10,6],[5],[7,9],[5,10,6]]):
            shared = token_scores(backend,prompt,choices)
            reference = []
            for option in choices:
                vocabulary = model(input_ids=torch.tensor([prompt+option[:-1]])).logits.float()[0]
                selected = vocabulary[len(prompt)-1:].log_softmax(dim=-1)
                reference.append(selected[torch.arange(len(option)),torch.tensor(option)].mean().item())
            delta = max(abs(a-b) for a,b in zip(shared,reference,strict=True))
            if delta > 3e-6:
                raise ValueError(f"Shared cache produced a different teacher-forced score: {delta}")
            max_error = max(max_error,delta)
        tied = score_letter_batch(backend,[(prompt,[[7,12],[7,12]],["first","second"],1)])
        if tied != [("first",0.0,3)]:
            raise ValueError("Option tie or paid-token accounting changed.")
    return max_error


def digest(path):
    with path.open("rb") as file:
        return file_digest(file,"sha256").hexdigest()


def run(args):
    import torch
    import transformers

    torch.set_num_threads(args.threads)
    max_error = verify_against_teacher_forcing(torch,transformers)
    print(f"Shared-cache teacher-forcing check: {max_error:.3g}",flush=True)
    if args.self_check:
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The CUDA fixture runner requires a confirmed CUDA device.")
    fixture = json.loads(args.fixtures.read_text())
    if (digest(args.model/"model.safetensors"),digest(args.model/"tokenizer.json")) != (
            fixture["weight_sha256"],fixture["tokenizer_sha256"]):
        raise ValueError("The local model bytes or vocabulary do not match these reference cases.")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, local_files_only=True, trust_remote_code=False,
        use_safetensors=True).to(args.device).eval()
    backend = SimpleNamespace(model=model,torch=torch,device=args.device)
    records = []
    before = perf_counter()
    for row in fixture["requests"]:
        prompt, choices, values, paid = (row[key] for key in ("prompt_ids","option_ids","options","paid"))
        actual,margin,generated = score_letter_batch(backend,[(prompt,choices,values,paid)])[0]
        submitted = len(prompt)+len(choices)*(max(map(len,choices))-1)
        if submitted != row["expected_submitted"] or generated != paid+len(choices[values.index(actual)]):
            raise ValueError(f"Numeric option token charge does not match the shared prefill: {row['id']}")
        records.append(dict(id=row["id"],value=actual,reference_value=row["expected_value"],
                            margin=margin,reference_margin=row["expected_margin"],
                            generated=generated,reference_generated=row["expected_generated"],submitted=submitted))
        print(len(records),len(fixture["requests"]),flush=True)
    if args.device == "cuda":
        torch.cuda.synchronize()
    audit = dict(device=args.device,versions={name:version(name) for name in ("torch","transformers")},
                 model=fixture["model"],revision=fixture["revision"],weight_sha256=fixture["weight_sha256"],
                 fixture_sha256=digest(args.fixtures),runner_sha256=digest(Path(__file__)),
                 fixture_choices_matched=sum(row["value"]==row["reference_value"] for row in records),
                 fixture_generated_matched=sum(row["generated"]==row["reference_generated"] for row in records),
                 teacher_forcing_max_error=max_error, elapsed_seconds=perf_counter()-before,
                 records=records,
                 scope="Torch numeric scorer preflight on archived development cases. Model files are pinned. "
                       "Timing covers numeric option scoring only, not generation or a whole policy.")
    tmp = args.output.with_suffix(".next")
    tmp.write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n")
    tmp.replace(args.output)
    print(audit["fixture_choices_matched"],len(records),"reference choices matched",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path)
    parser.add_argument("--fixtures",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--self-check",action="store_true")
    args = parser.parse_args()
    if not args.self_check and (args.model is None or args.fixtures is None or args.output is None):
        parser.error("An actual fixture run requires --model, --fixtures and --output.")
    run(args)
