import json
import unittest
from unittest.mock import patch
import numpy as np
from scripts.joint_boosted_value_v3 import fit_head,head_value,extra_features,fit_value,predict
from scripts.joint_budgeted_v3 import choose
from scripts.joint_actions_v2 import ACTION_IDS
from scripts.joint_actions_v2 import REFERENCE,resource_features,fit_resources as absolute_resources
from scripts.joint_paired_resources_v3 import fit_resources as paired_resources
from voc_controller.state import State


class JointV3DevelopmentTests(unittest.TestCase):
    def test_tree_ensemble_can_learn_interaction_and_survive_json_roundtrip(self):
        x=np.tile(np.array([[0.,0.],[0.,1.],[1.,0.],[1.,1.]]),(16,1))
        y=np.c_[np.logical_xor(x[:,0],x[:,1]).astype(float),.5+.2*x[:,0],1.+.5*x[:,1]]
        head=fit_head(x,y,2,.1,rounds=48,min_leaf=8,rate=.2)
        copied=json.loads(json.dumps(head));pred=np.array([head_value(copied,row) for row in x])
        self.assertLess(np.mean((pred[:,0]-y[:,0])**2),.01)
        np.testing.assert_allclose(pred,np.array([head_value(head,row) for row in x]),rtol=0,atol=0)

    def test_budgeted_mode_records_an_allowed_predicted_quality_tradeoff(self):
        states=[State(str(i),'Question',(1,2),(3,)*256,'1+1=2','length',5632,42,0.,0.) for i in range(2)]
        values={a:{'probability':.79 if a=='STOP' else .8 if a=='CONTINUE512' else .1,
            'action_tokens':500 if a=='STOP' else 1000,'submitted_tokens':500 if a=='STOP' else 1500,
            'inference_calls':1 if a=='STOP' else 2,'tool_calls':int(a=='VERIFY512')} for a in ACTION_IDS}
        model={'gpu_usd_per_hour':.7,'gain_error_radius':{},'resource_heads':{
            'action_wall_seconds':[0,1,1,.1,.1,.05,.03],
            'action_mean_latency_seconds':[0,.5,.2,.05,.05,.02,.01]}}
        with patch('scripts.joint_budgeted_v3.predict',return_value=values):
            actions,_,_,meta=choose(model,states,np.zeros((2,2)))
        self.assertEqual(actions,['STOP']*2);self.assertFalse(meta['fallback']);self.assertTrue(meta['predicted_constraints_feasible'])
        self.assertLess(meta['predicted_accuracy'],meta['reference_predicted_accuracy'])

    def test_extra_features_use_prefix_and_question_without_gold(self):
        state=State('q','Each box has 12. How many are left?',(1,),(2,),'12 + 3 = 15.','length',5632,42,0.,0.)
        x=extra_features(state);self.assertEqual(x.shape,(12,));self.assertTrue(np.isfinite(x).all())
        self.assertEqual(x[1],1.);self.assertEqual(x[6],1.)

    def test_progress_feature_ridge_preserves_constant_targets_after_serialization(self):
        states=[State(str(i),f'{i+1} boxes and 12 pens. How many are left?',(1,),(2,)*256,
            f'12 + {i+1} = {i+13}.','length',5632,42,0.,0.) for i in range(16)]
        targets={a:[.6+.03*j,.3+.1*j,.5+.2*j] for j,a in enumerate(ACTION_IDS)}
        items=[{'state':s.to_dict(),'question_key':s.question,'observed':targets} for s in states]
        emb=np.zeros((16,1024),np.float32);model=json.loads(json.dumps(fit_value(items,emb,'linear_counts_progress',100.)))
        p=predict(model,states[0].to_dict(),emb[0])
        for a,target in targets.items():
            self.assertAlmostEqual(p[a]['probability'],target[0]);self.assertAlmostEqual(p[a]['action_tokens']/1024,target[1])
            self.assertAlmostEqual(p[a]['submitted_tokens']/1024,target[2])

    def paired_fixture(self):
        rng=np.random.default_rng(7);pred={};batches=[];beta=np.array([15.,4,2,1,.5,.5,.5]);lat=np.array([5.,2,1,.5,.2,.1,.1])
        for b in range(3):
            ids=[f'{b}:{j}' for j in range(8)]
            for j,pid in enumerate(ids):
                pred[pid]={a:{'action_tokens':1024*(.3+.06*j+.1*b)*(1+.25*k),
                    'submitted_tokens':1024*(.5+.05*j+.2*b)*(1+.1*k),
                    'inference_calls':1 if a=='STOP' else 2,'tool_calls':int(a=='VERIFY512')} for k,a in enumerate(ACTION_IDS)}
            for repeat in range(2):
                plans=[(a,[a]*8) for a in ACTION_IDS]+[(None,rng.choice(ACTION_IDS,8).tolist()) for _ in range(10)]
                for target,acts in plans:
                    x=resource_features([pred[p] for p in ids],acts)
                    batches.append({'block_index':b,'repeat':repeat,'kind':'uniform' if target else 'mixed',
                        'target_action_id':target,'action_wall_seconds':float(x@beta+20*b),
                        'queries':[{'state':{'problem_id':pid},'decision':{'action_id':a},'latency_seconds':float(x@lat+10*b)} for pid,a in zip(ids,acts)]})
        return batches,pred,beta

    def test_paired_resource_contrasts_reduce_hidden_block_offset_confounding(self):
        batches,pred,beta=self.paired_fixture();errors={}
        for name,fit in (('absolute',absolute_resources),('paired',paired_resources)):
            heads=fit(batches,pred);self.assertTrue(all(np.all(np.array(c)>=0) for c in heads.values()))
            error=[]
            for b in batches:
                values=[pred[q['state']['problem_id']] for q in b['queries']]
                x=resource_features(values,[q['decision']['action_id'] for q in b['queries']])-resource_features(values,[REFERENCE]*8)
                error.append(float(x@(np.array(heads['action_wall_seconds'])-beta)))
            errors[name]=np.mean(np.array(error)**2)
        self.assertLess(errors['paired'],.1);self.assertLess(errors['paired'],errors['absolute']/10)

    def test_paired_resources_reject_missing_reference(self):
        batches,pred,_=self.paired_fixture()
        batches=[b for b in batches if not (b['block_index']==0 and b['repeat']==0 and b['target_action_id']==REFERENCE)]
        with self.assertRaisesRegex(ValueError,'Missing paired'):paired_resources(batches,pred)

    def test_paired_resources_reject_different_question_membership(self):
        batches,pred,_=self.paired_fixture();batches[0]['queries'][0]['state']['problem_id']='1:0'
        with self.assertRaisesRegex(ValueError,'same question block'):paired_resources(batches,pred)


if __name__=='__main__':unittest.main()
