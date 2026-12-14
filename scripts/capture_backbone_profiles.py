"""Pin public candidate model metadata and audit token boundaries without weights."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen

MODELS = (
    ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
    ("Qwen/Qwen3-1.7B", None),
    ("Qwen/Qwen3-4B", None),
    ("deepseek-ai/DeepSeek-R1-Distill-Llama-8B", None),
)
FILES = ("config.json", "tokenizer_config.json", "tokenizer.json", "generation_config.json")


def fetch(url):
    request = Request(url, headers={"User-Agent": "backbone-metadata-audit/1.0"})
    with urlopen(request, timeout=60) as response:
        raw = response.read(32 * 1024**2 + 1)
    if len(raw) > 32 * 1024**2:
        raise ValueError("Metadata file unexpectedly large")
    return raw


def capture(output, cache):
    from transformers import AutoTokenizer

    output, cache = Path(output), Path(cache)
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for model_id, frozen_revision in MODELS:
        api_url = "https://huggingface.co/api/models/" + model_id
        info = json.loads(fetch(api_url))
        revision = frozen_revision or info["sha"]
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("Require a full immutable model revision")
        if info["sha"] != revision:
            api_url += "/revision/" + revision
            info = json.loads(fetch(api_url))
        if info["sha"] != revision:
            raise ValueError("Model metadata and selected revision differ")
        directory = cache / model_id.replace("/", "--") / revision
        directory.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for name in FILES:
            raw = fetch(f"https://huggingface.co/{model_id}/resolve/{revision}/{name}")
            json.loads(raw)
            (directory / name).write_bytes(raw)
            hashes[name] = hashlib.sha256(raw).hexdigest()
        config = json.loads((directory / "config.json").read_text())
        generation = json.loads((directory / "generation_config.json").read_text())
        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
        template_prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": "What is 2 + 2?"}],
            add_generation_prompt=True, tokenize=False, enable_thinking=True,
        )
        open_ids = tokenizer.encode("<think>", add_special_tokens=False)
        close_ids = tokenizer.encode("</think>", add_special_tokens=False)
        # This only records adapter needs; it does not silently change the current runner.
        prefix_mode = "native_think_open" if template_prompt.endswith("<think>\n") else "append_think_open"
        actual_prompt = template_prompt + ("<think>\n" if prefix_mode == "append_think_open" else "")
        ids = tokenizer.encode(actual_prompt, add_special_tokens=False)
        decoded = tokenizer.decode(ids, skip_special_tokens=False)
        eos = generation.get("eos_token_id", tokenizer.eos_token_id)
        eos = [eos] if isinstance(eos, int) else eos
        parameters = info.get("safetensors", {}).get("total")
        records.append({
            "model_id": model_id, "revision": revision,
            "metadata_source": api_url,
            "model_card": f"https://huggingface.co/{model_id}",
            "model_type": config["model_type"],
            "hidden_size": config["hidden_size"],
            "layers": config["num_hidden_layers"],
            "max_position_embeddings": config["max_position_embeddings"],
            "weight_dtype_declared": config.get("torch_dtype", config.get("dtype")),
            "parameters_metadata": parameters,
            "fp16_weight_gib_estimate": parameters * 2 / 1024**3 if parameters else None,
            "memory_estimate_basis": "Serialized parameter metadata times two bytes; tied tensors may be counted twice. This is not measured resident GPU memory.",
            "memory_estimate_excludes": "KV cache, activations, runtime, and a separate feature-model copy",
            "file_sha256": hashes,
            "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
            "think_open_ids": open_ids, "think_close_ids": close_ids, "eos_ids": eos,
            "prefix_adapter_required": prefix_mode,
            "probe_prompt_ids": ids,
            "probe_prompt_sha256": hashlib.sha256(actual_prompt.encode()).hexdigest(),
            "prompt_roundtrip_exact": decoded == actual_prompt,
            "single_token_reasoning_boundary": len(open_ids) == len(close_ids) == 1,
            "current_runner_model_type_supported": config["model_type"] == "qwen3",
            "current_pilot_model_and_feature_binding_match": (model_id, revision) == MODELS[0],
            "gpu_runtime_tested_in_this_audit": False,
            "performance_measured_in_this_audit": False,
        })
        print(json.dumps({"model": model_id, "revision": revision, "adapter": prefix_mode}), flush=True)
    record = {
        "schema": 1, "captured_utc": datetime.now(timezone.utc).isoformat(),
        "tokenizer_environment": {p: importlib.metadata.version(p) for p in ("transformers", "tokenizers", "jinja2", "huggingface-hub")},
        "scope": "Public metadata and local tokenizer checks only; no model weights or task outcomes",
        "model_selection_status": "Candidate matrix; a confirmation protocol and hardware validation remain required",
        "models": records,
    }
    (output / "profiles.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--cache", required=True)
    args = parser.parse_args()
    capture(args.output, args.cache)
