import json,unittest
from unittest.mock import patch
import numpy as np
from scripts.semantic_advantage_head import fit_projection,project,fit,predict,weighted_ridge
from scripts.joint_actions_v2 import ACTION_IDS


class SemanticAdvantageTests(unittest.TestCase):
    def test_dual_weighted_ridge_matches_primal_analytic_solution(self):
        rng=np.random.default_rng(4);x=np.c_[np.ones(12),rng.normal(size=(12,30))];y=rng.normal(size=(12,3));w=np.linspace(.25,1,12);penalty=np.r_[1.,np.repeat(100.,30)]
        expected=np.linalg.solve(x.T@(w[:,None]*x)+np.diag(penalty),x.T@(w[:,None]*y))
        np.testing.assert_allclose(weighted_ridge(x,y,w,penalty),expected,atol=1e-12,rtol=1e-12)

    def test_full_semantic_head_retains_all_frozen_coordinates(self):
        rng=np.random.default_rng(2);h=rng.normal(size=(80,40));signal=np.where(h[:,0]>0,1.,-1.)
        priors=[{a:dict(probability=.6,action_tokens=300.,submitted_tokens=500.,inference_calls=1 if j==0 else 2,tool_calls=int(j==4)) for j,a in enumerate(ACTION_IDS)} for _ in h]
        items=[dict(state={},observed={a:[.5 if j==0 else .5+.2*s,.3,.5] for j,a in enumerate(ACTION_IDS)}) for s in signal]
        with patch('scripts.semantic_advantage_head.inputs',return_value=np.zeros((80,42))):
            model=fit(items,priors,'full_ridge100',h,old_count=8)
            result=predict(json.loads(json.dumps(model)),[{}]*80,priors,h)
        self.assertEqual(model['projection']['schema'],'row_normalized_full_v1')
        self.assertEqual(len(model['mean']),82);self.assertNotIn('basis',model['projection'])
        self.assertTrue(all(r['STOP']['gain_over_stop']==0 for r in result))

    def test_semantic_dispatch_rejects_missing_features(self):
        from scripts.advantage_models import predict as dispatch
        with self.assertRaises(ValueError):dispatch({'schema':'semantic_stop_relative_advantage_v1'},[],[])

    def test_projection_is_portable_and_does_not_refit_on_query_batch(self):
        rng=np.random.default_rng(8);h=rng.normal(size=(70,40));p=fit_projection(h[:50]);saved=json.dumps(p)
        alone=project(p,h[50:51]);group=project(json.loads(saved),h[50:])
        np.testing.assert_allclose(alone,group[:1],atol=1e-12);self.assertEqual(json.dumps(p),saved)
        with self.assertRaises(ValueError):project(p,np.ones((1,39)))

    def test_semantics_can_learn_contrasts_with_identical_probability_inputs(self):
        rng=np.random.default_rng(9);h=rng.normal(size=(120,40));signal=np.where(h[:,0]>0,1.,-1.)
        priors=[{a:dict(probability=.6,action_tokens=300.,submitted_tokens=500.,inference_calls=1 if j==0 else 2,tool_calls=int(j==4)) for j,a in enumerate(ACTION_IDS)} for _ in h]
        items=[dict(state={},observed={a:[.5 if j==0 else .5+.2*s,.3,.5] for j,a in enumerate(ACTION_IDS)}) for s in signal]
        with patch('scripts.semantic_advantage_head.inputs',return_value=np.zeros((120,42))):
            model=fit(items,priors,'semantic_ridge10',h,old_count=8)
            result=predict(json.loads(json.dumps(model)),[{}]*120,priors,h)
        gains=np.array([r['CONTINUE512']['gain_over_stop'] for r in result])
        self.assertGreater(gains[signal>0].mean()-gains[signal<0].mean(),.1)
        self.assertTrue(all(r['STOP']['gain_over_stop']==0 for r in result))
        self.assertEqual(model['extra_encoder_forwards'],0)


if __name__=='__main__':unittest.main()
