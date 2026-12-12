"""Run the original inference implementation with the replication inputs and outputs."""

import hashlib
import importlib.util
from pathlib import Path


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    source = here.parent / "v68-randomized-stopping" / "infer.py"
    if hashlib.sha256(source.read_bytes()).hexdigest() != "b38a815ec6adf15216ed2535ed77702f1f9fb1a6dcda496410f3970e6f2ef27d":
        raise ValueError("The original inference implementation has changed")
    spec = importlib.util.spec_from_file_location("frozen_stopping_inference", source)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.HERE = here
    runner.main("test")
