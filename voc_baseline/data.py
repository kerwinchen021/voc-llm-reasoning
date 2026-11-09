from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

from .config import DataConfig


@dataclass(frozen=True)
class Problem:
    id: str
    question: str
    answer: str
    grader: str


def partition_for(question: str) -> str:
    """Group by the original question, independently of run seed and prefix."""
    normalized = " ".join(question.split())
    bucket = int(hashlib.sha256(normalized.encode()).hexdigest(), 16) % 10
    return "validation" if bucket < 2 else "train"


def load_problems(config: DataConfig) -> tuple[list[Problem], dict]:
    problems = []
    if config.source == "jsonl":
        if not config.path:
            raise ValueError("JSONL data requires data.path")
        content = Path(config.path).read_bytes()
        for line in content.decode().splitlines():
            if line.strip():
                row = json.loads(line)
                problems.append(Problem(str(row["id"]), row["question"], str(row["answer"]), row.get("grader", "numeric")))
        metadata = {"source": str(config.path), "sha256": hashlib.sha256(content).hexdigest()}
    else:
        try:
            from datasets import load_dataset
            from huggingface_hub import HfApi
        except ImportError as exc:
            raise RuntimeError("Install real inference dependencies: pip install -e '.[hf]'") from exc
        dataset_id = "openai/gsm8k" if config.source == "gsm8k" else "HuggingFaceH4/MATH-500"
        # Resolve the mutable branch once and download that exact snapshot.
        revision = HfApi().dataset_info(dataset_id, revision=config.revision).sha
        args = (dataset_id, "main") if config.source == "gsm8k" else (dataset_id,)
        dataset = load_dataset(*args, split=config.split, revision=revision)
        for index, row in enumerate(dataset):
            if config.source == "gsm8k":
                if "####" not in row["answer"]:
                    raise ValueError(f"Missing GSM8K gold delimiter at index {index}")
                answer = row["answer"].rsplit("####", 1)[1].strip()
                problems.append(Problem(f"gsm8k:{config.split}:{index}", row["question"], answer, "numeric"))
            else:
                problems.append(Problem(f"math500:{row['unique_id']}", row["problem"], row["answer"], "math"))
        metadata = {"source": dataset_id, "resolved_revision": revision, "fingerprint": dataset._fingerprint}
    if any(not p.id or not p.question.strip() or not p.answer.strip() for p in problems):
        raise ValueError("Empty problem ID, question or gold answer")
    if len({p.id for p in problems}) != len(problems):
        raise ValueError("Duplicate problem IDs")
    if any(p.grader not in {"numeric", "numeric_v2", "math"} for p in problems):
        raise ValueError("Unknown grader")
    if config.partition != "all":
        problems = [p for p in problems if partition_for(p.question) == config.partition]
    random.Random(config.seed).shuffle(problems)
    if config.limit is not None:
        problems = problems[:config.limit]
    if not problems:
        raise ValueError("No problems selected")
    metadata.update(split=config.split, partition=config.partition, selection_seed=config.seed, ids=[p.id for p in problems])
    return problems, metadata
