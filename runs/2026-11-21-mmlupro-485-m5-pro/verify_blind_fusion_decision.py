"""Check the readout-only production decision against every frozen archive choice."""

from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from freeze_mmlupro_blind_fusion_replication import NAME as REGISTERED
from mmlupro_blind_fusion_decision import BlindFusion
from mmlupro_blind_option_fusion_cross_source import NAME as REPLAY
from mmlupro_blind_option_vectors import NAME as VECTORS
from mmlupro_option_rank_transfer import target_cases
from mmlupro_v60_submitted_audit import read
import portable_voc


def verify(root):
    registration = read(root / REGISTERED / "REGISTRATION.json")
    decision = BlindFusion(registration)
    records = read(root / VECTORS / "AUDIT.json")["cases"]
    replay = read(root / REPLAY / "AUDIT.json")["experiments"]["112"]["target_picks"]
    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    cases, _, _ = target_cases(root, tokenizer)
    answered = 0
    for row in cases:
        key = f'{row["id"]}/{row["seed"]}'
        observation = records[key]
        traits, first, needs_short = decision.first(observation["options"], row["score"], row["count"])
        assert np.allclose(traits, row["features"]["number_shape"], rtol=0., atol=1e-12)
        assert needs_short == (replay[key]["action"] == "112")
        selected = decision.after_short(row["score"], traits, observation["profiles"]["112"]) if needs_short else first
        assert selected == replay[key]["option"]
        answered += int(needs_short)
    assert len(cases) == registration["reproduced_development_decisions"] and answered == 3
    print(f"Verified {len(cases)} decisions, {answered} 112-token calls and every option feature.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve())
