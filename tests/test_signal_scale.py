import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import scripts.analyze_signal_scale as analysis
from scripts.run_repeated_pilot import hidden_hash
from scripts.signal_scale_model import fit_candidate, predict_candidate, select
from scripts.repeated_pilot_model import targets


class SignalScaleTests(unittest.TestCase):
    def test_uninformative_training_favors_constant_fallback(self):
        rng=np.random.default_rng(6);x=rng.normal(size=(24,5));h=rng.normal(size=(24,12))
        correct=np.zeros((24,4,3));correct[:,:,2]=1
        y=targets(correct,np.full_like(correct,500))
        truth=correct.mean(1)-correct.mean(1)[:,:1]
        config={"candidates":[dict(mode="numeric",alpha=100),dict(mode="full_hidden",alpha=1),dict(mode="constant",alpha=0)]}
        chosen,_=select(x,h,y,truth,config,9,4)
        self.assertEqual(chosen["mode"],"constant")

    def test_exported_full_state_fit_does_not_adapt_to_heldout_distribution(self):
        rng=np.random.default_rng(9);x=rng.normal(size=(24,5));h=rng.normal(size=(24,12))
        y=targets(rng.integers(0,2,size=(24,4,3)),rng.uniform(128,900,size=(24,4,3)))
        for mode in ("full_hidden","full_hidden_numeric"):
            head=fit_candidate(x,h,y,dict(mode=mode,alpha=.1));before=copy.deepcopy(head)
            first=predict_candidate(head,x[:1],h[:1])
            predict_candidate(head,x*1e9,h*1e9)
            after=predict_candidate(json.loads(json.dumps(head)),x[:1],h[:1])
            self.assertEqual(head,before)
            for a,b in zip(first,after):np.testing.assert_allclose(a,b)

    def test_incomplete_data_never_reads_answers(self):
        with TemporaryDirectory() as directory:
            source=Path(directory)
            for status,fixture in (("interrupted",False),("complete",True)):
                (source/"manifest.json").write_text(json.dumps(dict(status=status,fixture_only=fixture)))
                with patch.object(analysis,"validate_bank",return_value={}),patch("pyarrow.parquet.read_table") as read:
                    with self.assertRaisesRegex(ValueError,"incomplete or fixture"):
                        analysis.analyze(source,source/"analysis")
                    read.assert_not_called()

    def test_late_or_modified_validation_decision_is_rejected(self):
        rows=[dict(id="q",prefix_sha256="prefix",outcomes_started_epoch=3)]
        hidden=np.ones((1,2),dtype=np.float32)
        manifest=dict(config=dict(batch_size=32),model_frozen_epoch=1,model_sha256="model")
        prediction=dict(ids=["q"],policies=dict(selected=dict(choices=[2],gain=[[0,0,1]],tokens=[[200,300,400]])))
        seal=dict(offset=0,role="validation",ids=["q"],sealed_epoch=2,model_sha256="model",prefix_sha256=["prefix"],hidden_sha256=hidden_hash(hidden),decisions=prediction)
        with patch.object(analysis,"decisions",return_value=prediction):
            analysis.audit_seals(rows,hidden,[seal],manifest,{})
            changed=copy.deepcopy(seal);changed["sealed_epoch"]=4
            with self.assertRaisesRegex(ValueError,"before outcomes"):analysis.audit_seals(rows,hidden,[changed],manifest,{})
            changed=copy.deepcopy(seal);changed["decisions"]["policies"]["selected"]["choices"]=[0]
            with self.assertRaisesRegex(ValueError,"changed decisions"):analysis.audit_seals(rows,hidden,[changed],manifest,{})

    def test_positive_utility_alone_cannot_pass_quality_and_cost_gate(self):
        gate=dict(minimum_validation_gain_mse_improvement=.05,minimum_validation_token_saving=.05,
                  maximum_validation_accuracy_drop=.01,interpretation="development only")
        reference=dict(gain_mse=.1,utility=.5,full_tokens=500,accuracy=.8)
        selected=dict(gain_mse=.08,utility=.6,full_tokens=501,accuracy=.78)
        result=analysis.development_gate(dict(training_gate_passed=True),dict(selected=selected,constant=reference,fixed384=reference),dict(gate=gate))
        self.assertFalse(result["passed"])
        self.assertFalse(result["checks"]["constant_tokens"])
        self.assertFalse(result["checks"]["constant_accuracy"])


if __name__=="__main__":unittest.main()
