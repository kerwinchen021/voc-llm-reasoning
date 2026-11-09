from __future__ import annotations

import hashlib
import importlib.metadata
import time
from dataclasses import dataclass
from pathlib import Path

from .config import ModelConfig, SamplingConfig


PROMPT = (
    "Solve the following mathematics problem. Reason carefully and explain your complete "
    "solution. End with the final answer in \\boxed{{}}.\n\nProblem:\n{question}"
)


@dataclass(frozen=True)
class Generation:
    token_ids: list[int]
    text: str
    finish_reason: str
    elapsed_s: float


def derived_seed(seed: int, problem_id: str, phase: str) -> int:
    value = f"{seed}:{problem_id}:{phase}".encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:4], "big")


def resolve_dtype(torch, device: str, requested: str) -> str:
    if requested != "auto":
        return requested
    if device == "cpu":
        return "float32"
    if device.startswith("cuda"):
        # The default PyTorch check includes emulation, including on a T4.
        # Choose BF16 only when the selected GPU supports it natively.
        with torch.cuda.device(device):
            if torch.cuda.is_bf16_supported(including_emulation=False):
                return "bfloat16"
    return "float16"


class HFBackend:
    """Single-device Qwen3 backend. Prefixes are continued as exact token IDs."""

    fixture_only = False

    def __init__(self, config: ModelConfig, sampling: SamplingConfig):
        try:
            import torch
            from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig
        except ImportError as exc:
            raise RuntimeError("Install real inference dependencies: pip install -e '.[hf]'") from exc
        self.torch, self.generation_config_cls = torch, GenerationConfig
        self.sampling = sampling
        device = config.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = resolve_dtype(torch, device, config.dtype)
        self.device = device
        options = dict(revision=config.revision, local_files_only=config.local_files_only, trust_remote_code=False)
        model_config = AutoConfig.from_pretrained(config.id, **options)
        if model_config.model_type != "qwen3":
            raise ValueError("This backend supports dense Qwen3 thinking models; other families need an explicit prompt adapter")
        resolved_revision = getattr(model_config, "_commit_hash", None)
        if resolved_revision and not Path(config.id).is_dir():
            options["revision"] = resolved_revision
        self.tokenizer = AutoTokenizer.from_pretrained(config.id, **options)
        self.model = AutoModelForCausalLM.from_pretrained(
            config.id, config=model_config, dtype=getattr(torch, dtype), use_safetensors=True, **options
        ).to(device)
        self.model.eval()
        self.model.requires_grad_(False)
        for marker in ("<think>", "</think>"):
            if len(self.encode(marker)) != 1:
                raise ValueError(f"Model tokenizer lacks a single-token {marker} marker")
        self.think_end = self.encode("</think>")[0]
        eos = self.model.generation_config.eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        self.eos_ids = [eos] if isinstance(eos, int) else list(eos)
        self.context_limit = self.model.config.max_position_embeddings
        self.metadata = {
            "backend": "transformers", "model_id": config.id,
            "requested_revision": config.revision,
            "resolved_revision": getattr(self.model.config, "_commit_hash", None),
            "device": device, "dtype": dtype,
            "gpu_name": torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
            "versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers")},
            "chat_template_sha256": hashlib.sha256(self.tokenizer.chat_template.encode()).hexdigest(),
            "context_limit": self.context_limit,
        }

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def prepare(self, question: str) -> list[int]:
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": PROMPT.format(question=question)}],
            tokenize=True, add_generation_prompt=True, enable_thinking=True,
        )
        # Start inside the reasoning section so the reasoning budget is unambiguous.
        return list(prompt) + self.encode("<think>\n")

    def finalization_suffix(self, reasoning: Generation) -> list[int]:
        return self.encode("\n\n" if reasoning.finish_reason == "think_end" else "\n</think>\n\n")

    def prepare_control(self, text: str) -> list[int]:
        return list(self.tokenizer.apply_chat_template(
            [{'role': 'user', 'content': text}], tokenize=True,
            add_generation_prompt=True, enable_thinking=False))

    def _synchronize(self) -> None:
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize(self.device)
        elif self.device == "mps":
            self.torch.mps.synchronize()

    def generate(self, prefix: list[int], max_tokens: int, seed: int, *, reasoning: bool, sampling=None) -> Generation:
        if len(prefix) + max_tokens > self.context_limit:
            raise ValueError("Requested generation exceeds model context; reduce budget or question length")
        torch = self.torch
        sampling = sampling or self.sampling
        torch.manual_seed(seed)
        stop_ids = self.eos_ids + ([self.think_end] if reasoning else [])
        kwargs = dict(
            max_new_tokens=max_tokens, do_sample=sampling.temperature > 0,
            num_beams=1, eos_token_id=stop_ids,
            pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            use_cache=True,
        )
        if sampling.temperature > 0:
            kwargs.update(temperature=sampling.temperature, top_p=sampling.top_p, top_k=sampling.top_k)
        inputs = torch.tensor([prefix], dtype=torch.long, device=self.device)
        self._synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(
                input_ids=inputs, attention_mask=torch.ones_like(inputs),
                generation_config=self.generation_config_cls(**kwargs),
            )
        self._synchronize()
        elapsed = time.perf_counter() - start
        tokens = output[0, len(prefix):].tolist()
        finish = "think_end" if reasoning and tokens and tokens[-1] == self.think_end else "eos" if tokens and tokens[-1] in self.eos_ids else "length"
        return Generation(tokens, self.tokenizer.decode(tokens, skip_special_tokens=True), finish, elapsed)


class FixtureBackend:
    """Scripted strings with character IDs, exclusively for offline harness checks."""

    fixture_only = True
    metadata = {"backend": "fixture", "token_unit": "unicode_character", "not_an_experiment": True}

    def encode(self, text: str) -> list[int]:
        return [ord(c) for c in text]

    def prepare(self, question: str) -> list[int]:
        return self.encode(PROMPT.format(question=question) + "\n<think>\n")

    def finalization_suffix(self, reasoning: Generation) -> list[int]:
        return self.encode("\n</think>\n\n")

    def prepare_control(self, text: str) -> list[int]:
        return self.encode(text)

    def generate(self, prefix: list[int], max_tokens: int, seed: int, *, reasoning: bool, sampling=None) -> Generation:
        if reasoning:
            text = ("Scripted reasoning. " * (max_tokens // 20 + 2))[:max_tokens]
        else:
            prompt = "".join(map(chr, prefix))
            if "What is 2 + 2?" in prompt:
                text = r"\boxed{4}"
            elif "What is 3 + 4?" in prompt:
                text = r"\boxed{8}"  # Deliberately wrong: check the denominator.
            else:
                text = "No final answer."  # Deliberately unparseable.
            text = text[:max_tokens]
        return Generation(self.encode(text), text, "length" if reasoning or len(text) == max_tokens else "eos", 0.0)
