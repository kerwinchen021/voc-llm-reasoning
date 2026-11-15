"""Explicit pinned-model adapters for prospective cross-backbone acquisition.

The existing repeated pilot keeps its original backend. These adapters require
the separately archived metadata/tokenizer contract and have no implicit model
fallback. Generation and feature extraction should run in separate processes
when the two model copies do not fit together.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path

from scripts.audit_compare_study import digest, require
from scripts.semantic_features import FrozenFeatures
from voc_baseline.inference import PROMPT
from voc_baseline.vllm_backend import VLLMBackend

PROFILES = Path(__file__).resolve().parents[1] / "artifacts/backbone-compatibility-20261114/profiles.json"


def profile_for(model_id):
    matches = [p for p in json.loads(PROFILES.read_text())["models"] if p["model_id"] == model_id]
    require(len(matches) == 1, "Model is not uniquely registered")
    profile = matches[0]
    require(profile["model_type"] in ("qwen3", "llama") and profile["single_token_reasoning_boundary"],
            "Unreviewed model family or reasoning boundary")
    return profile


def verify_snapshot(profile, directory):
    directory = Path(directory)
    for filename, expected in profile["file_sha256"].items():
        require(digest(directory / filename) == expected, "Changed pinned metadata: " + filename)


def verify_tokenizer(profile, tokenizer):
    require(hashlib.sha256(tokenizer.chat_template.encode()).hexdigest() == profile["chat_template_sha256"],
            "Changed chat template")
    for marker, key in (("<think>", "think_open_ids"), ("</think>", "think_close_ids")):
        require(tokenizer.encode(marker, add_special_tokens=False) == profile[key], "Changed reasoning marker")


def prepare_prompt(tokenizer, profile, question):
    verify_tokenizer(profile, tokenizer)
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT.format(question=question)}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True)
    native = text.endswith("<think>\n")
    mode = profile["prefix_adapter_required"]
    require(mode in ("native_think_open", "append_think_open"), "Unknown prompt adapter")
    require(native == (mode == "native_think_open"), "Thinking prefix changed from registered template")
    if not native:
        text += "<think>\n"
    ids = tokenizer.encode(text, add_special_tokens=False)
    require(tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) == text,
            "Prompt is not token-roundtrip exact")
    return ids


class PinnedVLLMBackend(VLLMBackend):
    """Same exact-token generation implementation, with an explicit prompt contract."""

    def __init__(self, config, sampling, *, gpu_memory_fraction=.85, max_num_seqs=16):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoConfig, AutoTokenizer
        from vllm import LLM, SamplingParams

        profile = profile_for(config.id)
        require(config.revision == profile["revision"], "Changed registered model revision")
        require(torch.cuda.is_available() and config.dtype == "float16", "Require CUDA FP16")
        require(.5 <= gpu_memory_fraction <= .9 and 1 <= max_num_seqs <= 16, "Unreviewed resource envelope")
        options = dict(revision=config.revision, local_files_only=True, trust_remote_code=False)
        snapshot = snapshot_download(config.id, revision=config.revision, local_files_only=True)
        verify_snapshot(profile, snapshot)
        model_config = AutoConfig.from_pretrained(config.id, **options)
        require(model_config.model_type == profile["model_type"] and
                model_config.hidden_size == profile["hidden_size"], "Changed model architecture")
        self.tokenizer = AutoTokenizer.from_pretrained(config.id, **options)
        verify_tokenizer(profile, self.tokenizer)
        self.profile, self.torch, self.device, self.sampling = profile, torch, "cuda", sampling
        self.params_cls = SamplingParams
        self.eos_ids, self.think_end = list(profile["eos_ids"]), profile["think_close_ids"][0]
        self.context_limit = min(8192, model_config.max_position_embeddings)
        self.engine = LLM(model=snapshot, tokenizer=snapshot, dtype="float16", trust_remote_code=False,
                          tensor_parallel_size=1, max_model_len=self.context_limit,
                          gpu_memory_utilization=gpu_memory_fraction, enforce_eager=True,
                          enable_prefix_caching=False, max_num_seqs=max_num_seqs, seed=42,
                          generation_config="vllm")
        actual = self.engine.llm_engine.vllm_config
        require(actual.model_config.enforce_eager and not actual.cache_config.enable_prefix_caching and
                str(actual.compilation_config.cudagraph_mode) == "NONE", "Changed execution mode")
        self.metadata = dict(backend="vllm", model_id=config.id, requested_revision=config.revision,
                             resolved_revision=config.revision, device="cuda", dtype="float16",
                             versions={p:importlib.metadata.version(p) for p in ("vllm", "torch", "transformers")},
                             profile_registry_sha256=digest(PROFILES), file_sha256=profile["file_sha256"],
                             chat_template_sha256=profile["chat_template_sha256"],
                             prefix_adapter=profile["prefix_adapter_required"], context_limit=self.context_limit,
                             prefix_caching=False, enforce_eager=True, max_num_seqs=max_num_seqs,
                             gpu_memory_fraction=gpu_memory_fraction,
                             timing_scope="Offline acquisition; stage reloads must be recorded separately")

    def prepare(self, question):
        return prepare_prompt(self.tokenizer, self.profile, question)

    def prepare_control(self, text):
        raise ValueError("This adapter only registers reasoning prompts; control prompts need their own protocol")


class PinnedFrozenFeatures(FrozenFeatures):
    """Reuse the exact-prefix extraction algorithm with registered frozen weights."""

    def __init__(self, model_id, revision):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModel

        profile = profile_for(model_id)
        require(revision == profile["revision"] and torch.cuda.is_available(), "Require pinned CUDA features")
        snapshot = snapshot_download(model_id, revision=revision, local_files_only=True)
        verify_snapshot(profile, snapshot)
        self.torch = torch
        self.model = AutoModel.from_pretrained(snapshot, torch_dtype=torch.float16, local_files_only=True,
                     trust_remote_code=False, attn_implementation="sdpa").to("cuda").eval()
        self.model.requires_grad_(False)
        require(self.model.config.hidden_size == profile["hidden_size"], "Changed feature width")
        self.metadata = dict(model_id=model_id, revision=revision, dtype="float16", device="cuda",
                             pooling="last exact prompt+reasoning token, no truncation, one state per forward",
                             width=profile["hidden_size"], frozen_parameters=True,
                             feature_cache_used_at_evaluation=False, profile_registry_sha256=digest(PROFILES),
                             versions={p:importlib.metadata.version(p) for p in ("torch", "transformers")})
