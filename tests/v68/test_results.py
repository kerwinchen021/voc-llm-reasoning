"""The committed development results agree with each other (results/ JSON, Markdown table, deployed weights' metadata)."""
import json

import pytest

from conftest import REPO


def test_results_table_and_weights_agree():
    S = json.loads((REPO / "results/dev_qwen3_0.6b.json").read_text())["summary"]
    meta = json.loads((REPO / "model/voc_v68_controller.json").read_text())
    table = (REPO / "results/dev_qwen3_0.6b_table.md").read_text()
    for mode, key in (("accuracy_first", "PG-greedy|0.05"), ("balanced", "PG-greedy|0.2"), ("token_first", "PG-greedy|0.4")):
        oof = meta["modes"][mode]["dev_out_of_fold"]
        assert S[key]["acc"] == pytest.approx(oof["acc"], abs=0.01)
        assert S[key]["tok"] == pytest.approx(oof["tok"], abs=0.01)
        assert f"{S[key]['acc']:.2f} | {S[key]['tok']:.0f}" in table
    assert S[key]["n"] == 4400
