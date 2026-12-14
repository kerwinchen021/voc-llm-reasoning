"""Shared fixtures for the v68 controller tests (CPU only, no torch needed). Run: pytest tests/v68 -q"""
import importlib.util
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(REPO / "grader"))


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"v68_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def te():
    """scripts/train_eval.py, imported with the repository's real cohort files."""
    os.environ.pop("VOC_DATA", None); os.environ.pop("VOC_COHORTS", None)
    return load_script("train_eval")


@pytest.fixture(scope="session")
def synth_bank(tmp_path_factory):
    from make_synthetic_bank import make_bank
    d = tmp_path_factory.mktemp("bank")
    make_bank(str(d), questions=24, seeds=2, pcadim=8, seed=1)
    return d
