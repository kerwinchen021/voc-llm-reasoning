import json
import unittest
from unittest.mock import patch
import numpy as np
from scripts.joint_actions_v2 import ACTION_IDS,REFERENCE
from scripts.joint_confidence_value_v3 import fit_value,predict
from scripts import train_joint_decision_v3 as trainer
from voc_controller.state import State


class JointConfidenceDevelopmentTests(unittest.TestCase):
    def test_frozen_head_feature_model_survives_json_without_changing_constant_targets(self):
        states=[State(str(i),f'{i+1} boxes and 12 pens.',(1,),(2,)*256,'12 + 3 = 15.','length',5632,42,0.,0.) for i in range(16)]
        targets={a:[.6+.03*j,.3+.1*j,.5+.2*j] for j,a in enumerate(ACTION_IDS)}
        items=[{'state':s.to_dict(),'question_key':s.question,'observed':targets} for s in states]
        emb=np.zeros((16,1032),np.float32);emb[:,1024:]=np.array([.2,.7,1.,.1,.01,.001,.02,0.])
        model=json.loads(json.dumps(fit_value(items,emb,'linear_head_confidence',100.)))
        self.assertTrue(model['requires_frozen_features']);self.assertTrue(model['requires_head_confidence'])
        values=predict(model,states[0].to_dict(),emb[0])
        for a,target in targets.items():
            self.assertAlmostEqual(values[a]['probability'],target[0]);self.assertAlmostEqual(values[a]['action_tokens']/1024,target[1])
            self.assertAlmostEqual(values[a]['submitted_tokens']/1024,target[2])

    def test_decision_selection_prefers_policy_accuracy_with_every_prediction_out_of_fit(self):
        old=8;items=[];calls=[]
        for i in range(72):
            s=State(str(i),f'Question {i}',(1,),(2,)*256,'1 + 1 = 2','length',5632,42,0.,0.)
            labels={a:[.9 if a=='STOP' else .8 if a==REFERENCE else .7,.3 if a=='STOP' else .6,.5 if a=='STOP' else 1.] for a in ACTION_IDS}
            items.append({'state':s.to_dict(),'question_key':s.question,'observed':labels})
        batches=[{'block_index':b,'prefix_wall_seconds':1.,'feature_stage':{'wall_seconds':.1},
            'queries':[{'state':items[old+8*b+i]['state']} for i in range(8)]} for b in range(8)]
        def fit(rows,emb,family,alpha):
            return {'fit_ids':{r['state']['problem_id'] for r in rows},'family':family,'encoder':{'family':'counts_math'}}
        def forecast(model,state,emb):
            self.assertNotIn(state['problem_id'],model['fit_ids']);calls.append(state['problem_id'])
            good=model['family']=='counts_math'
            return {a:{'probability':(.9 if a=='STOP' else .8 if a==REFERENCE else .7) if good else .5,
                'action_tokens':1024*(.3 if a=='STOP' else .6),'submitted_tokens':1024*(.5 if a=='STOP' else 1.)} for a in ACTION_IDS}
        def attach(model,bs,pred,all_items,ids,rate):
            self.assertEqual(set(pred),{all_items[i]['state']['problem_id'] for i in ids})
            self.assertTrue(set(pred)<=model['fit_ids'])
            return model
        def choose(model,states,emb,**kwargs):
            action=REFERENCE if model['family']=='counts_math' else 'STOP'
            return [action]*8,[forecast(model,s.to_dict(),e) for s,e in zip(states,emb)],None,{'fallback':False}
        with patch.object(trainer,'VALUE_FAMILIES',('counts_math','linear_head_confidence')),patch.object(trainer,'ALPHAS',(100.,)),\
            patch.object(trainer,'fit_value',side_effect=fit),patch.object(trainer,'predict',side_effect=forecast),\
            patch.object(trainer,'attach_resources',side_effect=attach),patch.object(trainer,'choose',side_effect=choose):
            chosen,_,grid=trainer.select_value(items,np.zeros((72,1032)),old,list(range(8)),4,batches,.7)
        self.assertTrue(calls);self.assertEqual(chosen['feature_family'],'linear_head_confidence')
        self.assertGreater(chosen['selection_score'],grid[0]['selection_score'])
        self.assertAlmostEqual(chosen['policy_mc_accuracy'],.9)


if __name__=='__main__':unittest.main()
