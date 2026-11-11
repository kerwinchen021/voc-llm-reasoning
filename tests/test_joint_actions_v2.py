import unittest
import json
from dataclasses import replace
from unittest.mock import patch
import numpy as np

from scripts.joint_actions_v2 import ACTION_IDS,SPECS,available,choose,plan_arrays,resource_features,fit_value,predict
from voc_controller.state import State


class JointActionControlTests(unittest.TestCase):
    def states(self,n=2):
        return [State(str(i),'Question',(1,2),(3,)*256,'2 + 2 = 5','length',5632,42,0.,0.) for i in range(n)]

    def values(self,*args):
        rows=((.7,500,500),(.73,600,900),(.8,1000,1500),(.81,1900,3000),(.9,800,1400),(.85,750,1000))
        return {name:{'probability':p,'action_tokens':g,'submitted_tokens':i,
            'inference_calls':1 if name=='STOP' else 2,'tool_calls':int(name=='VERIFY512')}
            for name,(p,g,i) in zip(ACTION_IDS,rows)}

    def model(self):
        return {'gpu_usd_per_hour':.7,'resource_heads':{
            'action_wall_seconds':[0,1,1,.1,.1,.05,.03],
            'action_mean_latency_seconds':[0,.5,.2,.05,.05,.02,.01]},
            'gain_error_radius':{a:0. for a in ACTION_IDS}}

    def test_meaningful_verification_can_improve_quality_within_both_caps(self):
        with patch('scripts.joint_actions_v2.predict',side_effect=self.values):
            actions,_,_,meta=choose(self.model(),self.states(),np.zeros((2,2)),controller_reserve_seconds=0)
        self.assertEqual(actions,['VERIFY512']*2);self.assertTrue(meta['predicted_constraints_feasible'])
        self.assertGreater(meta['predicted_accuracy'],meta['reference_predicted_accuracy'])

    def test_no_executable_check_means_no_verify_and_restart_can_be_selected(self):
        states=[replace(s,text='We need a different approach') for s in self.states()]
        self.assertNotIn('VERIFY512',available(states[0]))
        with patch('scripts.joint_actions_v2.predict',side_effect=self.values):
            actions,_,_,_=choose(self.model(),states,np.zeros((2,2)),controller_reserve_seconds=0)
        self.assertEqual(actions,['RESTART512']*2)

    def test_finished_reasoning_only_stops(self):
        states=[replace(s,finish_reason='think_end') for s in self.states()]
        with patch('scripts.joint_actions_v2.predict',side_effect=self.values):
            actions,_,_,_=choose(self.model(),states,np.zeros((2,2)),controller_reserve_seconds=0)
        self.assertEqual(actions,['STOP']*2)

    def test_fallback_does_not_erase_paid_overhead(self):
        with patch('scripts.joint_actions_v2.predict',side_effect=self.values):
            actions,_,resource,meta=choose(self.model(),self.states(),np.zeros((2,2)),feature_seconds=20.)
        self.assertEqual(actions,['CONTINUE512']*2);self.assertTrue(meta['fallback'])
        self.assertTrue(meta['fallback_may_exceed_requested_caps']);self.assertGreater(resource['batch_seconds'],20.)

    def test_vectorized_remaining_work_matches_every_scalar_plan(self):
        states=self.states();values=[self.values() for _ in states]
        indices,_,_,x,_=plan_arrays(states,values,{},0.,prune=False)
        for ids,vector in zip(indices,x):
            np.testing.assert_allclose(vector,resource_features(values,[ACTION_IDS[int(i)] for i in ids]))

    def test_pruning_preserves_exact_predicted_optimum_across_objectives(self):
        rng=np.random.default_rng(20261111);states=self.states(3);model=self.model()
        for _ in range(12):
            tables=[]
            for s in states:
                row=self.values()
                for name in ACTION_IDS:
                    row[name].update(probability=float(rng.uniform(.3,.95)),action_tokens=float(rng.uniform(100,2000)),submitted_tokens=float(rng.uniform(100,4000)))
                tables.append(row)
            def prediction(_model,state,_embedding):return tables[int(state['problem_id'])]
            for mode in ('guarded','utility','token_only','accuracy_only'):
                with patch('scripts.joint_actions_v2.predict',side_effect=prediction):
                    full=choose(model,states,np.zeros((3,2)),mode=mode,prune=False,controller_reserve_seconds=0)
                    pruned=choose(model,states,np.zeros((3,2)),mode=mode,prune=True,controller_reserve_seconds=0)
                def score(result):
                    actions,_,resource,meta=result
                    p=meta['predicted_accuracy']
                    if mode=='guarded':return meta['risk_adjusted_predicted_accuracy']
                    if mode=='utility':return p-.1*resource['gpu_usd_per_query']/.001-.05*resource['mean_latency_seconds']/30
                    if mode=='token_only':return p-.1*np.mean([v[a]['action_tokens']/1024 for v,a in zip(tables,actions)])
                    return p
                self.assertEqual(full[3]['fallback'],pruned[3]['fallback'])
                self.assertAlmostEqual(score(full),score(pruned),places=10)

    def test_negative_resource_coefficients_cannot_use_monotone_pruning(self):
        model=self.model();model['resource_heads']['action_wall_seconds'][1]=-1.
        with self.assertRaises(ValueError):choose(model,self.states(),np.zeros((2,2)))

    def test_centered_kernel_heads_reproduce_constant_action_targets_after_json_roundtrip(self):
        states=self.states(8);items=[]
        for state in states:
            observed={a:[v['probability'],v['action_tokens']/1024,v['submitted_tokens']/1024] for a,v in self.values().items()}
            items.append({'state':state.to_dict(),'question_key':state.problem_id,'observed':observed})
        embeddings=np.random.default_rng(42).normal(size=(8,4)).astype(np.float32)
        model=fit_value(items,embeddings,'kernel_math_4',.1)
        copied=json.loads(json.dumps(model))
        for a in ACTION_IDS:
            left=predict(model,states[0].to_dict(),embeddings[0])[a]
            right=predict(copied,states[0].to_dict(),embeddings[0])[a]
            self.assertAlmostEqual(left['probability'],self.values()[a]['probability'])
            self.assertEqual(left,right)


if __name__=='__main__':unittest.main()
