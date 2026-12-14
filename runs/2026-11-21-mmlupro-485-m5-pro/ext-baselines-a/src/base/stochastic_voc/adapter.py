"""Read-only adapters around the repository's existing checkpoint loader."""
from __future__ import annotations
import hashlib
import json
import time
from pathlib import Path

from voc_controller.model import load_controller


class FrozenQAdapter:
    def __init__(self, path, *, expected_sha256=None, allow_fixture=False):
        raw=Path(path).read_bytes()
        self.sha256=hashlib.sha256(raw).hexdigest()
        if expected_sha256 is not None and self.sha256!=expected_sha256:
            raise ValueError('Checkpoint SHA256 mismatch')
        artifact=json.loads(raw)
        if artifact.get('fixture_only') and not allow_fixture:
            raise ValueError('Fixture checkpoints are not research evidence')
        if artifact.get('family') not in (None,'gain_cost_v1'):
            raise ValueError('The selected artifact is not a supported action-value predictor')
        if 'collection_manifest' not in artifact:
            raise ValueError('Checkpoint lacks collection provenance')
        self.model=load_controller(artifact)
        self.artifact=artifact
        self.path=str(path)

    def predict(self, state, feasible_actions):
        started=time.perf_counter()
        greedy,predictions=self.model.choose(state,feasible_actions,conservative=False)
        if set(feasible_actions)-set(predictions):
            raise ValueError('Checkpoint has no fitted head for a feasible action')
        return greedy,{a:float(predictions[a]['mean']) for a in feasible_actions},predictions,time.perf_counter()-started

    def select(self, policy, state, feasible_actions, rng, *, decision_index=0, max_decisions=1):
        if type(max_decisions) is not int or max_decisions<1 or type(decision_index) is not int or decision_index<0:
            raise ValueError('Invalid decision-count guard')
        if decision_index>=max_decisions:
            raise ValueError('Decision cap reached; this runner cannot begin another intervention')
        started=time.perf_counter()
        greedy,q,predictions,_=self.predict(state,feasible_actions)
        decision=policy.select_action(state,q,feasible_actions,rng)
        return decision,predictions,time.perf_counter()-started,greedy
