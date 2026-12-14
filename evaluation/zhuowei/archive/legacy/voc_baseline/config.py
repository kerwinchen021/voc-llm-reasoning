from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class ModelConfig:
    id: str = "Qwen/Qwen3-0.6B"
    revision: str = "main"
    device: str = "auto"
    dtype: str = "auto"
    local_files_only: bool = False


@dataclass
class DataConfig:
    source: str = "gsm8k"
    split: str = "train"
    partition: str = "train"
    revision: str = "main"
    limit: int | None = 20
    seed: int = 42
    path: str | None = None


@dataclass
class SamplingConfig:
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20


@dataclass
class RunConfig:
    name: str = "gsm8k-dev"
    backend: str = "hf"
    purpose: str = "development"
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    reasoning_budgets: list[int] = field(default_factory=lambda: [512, 1024, 2048])
    answer_budget: int = 128
    seeds: list[int] = field(default_factory=lambda: [42])

    def validate(self) -> None:
        if self.backend not in {"hf", "vllm", "fixture"}:
            raise ValueError("backend must be hf, vllm or fixture")
        if self.purpose not in {"development", "evaluation", "fixture"}:
            raise ValueError("Unknown run purpose")
        if self.backend == "fixture" and (
            self.purpose != "fixture" or self.data.source != "jsonl"
        ):
            raise ValueError("Fixture backend is only for local fixture data, not benchmarks")
        if self.backend in {"hf", "vllm"} and self.purpose == "fixture":
            raise ValueError("Use development or evaluation for real-model runs")
        if self.data.source not in {"gsm8k", "math500", "jsonl"}:
            raise ValueError("data.source must be gsm8k, math500 or jsonl")
        if self.data.source == "math500" and (
            self.data.split != "test" or self.purpose != "evaluation"
        ):
            raise ValueError("MATH-500 is held-out test data; use purpose=evaluation")
        if self.data.source == "gsm8k":
            if self.data.split not in {"train", "test"}:
                raise ValueError("GSM8K split must be train or test")
            if self.data.split == "test" and self.purpose != "evaluation":
                raise ValueError("Use GSM8K training data for development")
        if self.data.partition not in {"all", "train", "validation"}:
            raise ValueError("Unknown partition")
        if self.data.split == "test" and self.data.partition != "all":
            raise ValueError("Do not partition the held-out test set for tuning")
        if self.data.limit is not None and (
            type(self.data.limit) is not int or self.data.limit <= 0
        ):
            raise ValueError("data.limit must be a positive integer or null")
        for label, values in (("reasoning_budgets", self.reasoning_budgets), ("seeds", self.seeds)):
            minimum = 1 if label == "reasoning_budgets" else 0
            if not values or any(type(x) is not int or x < minimum for x in values):
                raise ValueError(f"Invalid {label}")
            if len(values) != len(set(values)):
                raise ValueError(f"Duplicate {label}")
        if type(self.answer_budget) is not int or self.answer_budget <= 0:
            raise ValueError("answer_budget must be a positive integer")
        if not 0 <= self.sampling.temperature <= 2:
            raise ValueError("temperature must be in [0, 2]")
        if not 0 < self.sampling.top_p <= 1 or self.sampling.top_k < 0:
            raise ValueError("Invalid top_p/top_k")
        if self.model.dtype not in {"auto", "float32", "float16", "bfloat16"}:
            raise ValueError("Unknown model dtype")

    def to_dict(self) -> dict:
        return asdict(self)


def load_config(path: str | Path) -> RunConfig:
    path = Path(path).resolve()
    raw = json.loads(path.read_text())
    for key, cls in (("model", ModelConfig), ("data", DataConfig), ("sampling", SamplingConfig)):
        if key in raw:
            raw[key] = cls(**raw[key])
    config = RunConfig(**raw)
    if config.data.path:
        config.data.path = str((path.parent / config.data.path).resolve())
    config.validate()
    return config
