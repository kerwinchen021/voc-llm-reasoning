import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from scripts.budget_gain import BUDGETS,choose,fit,predictions
from scripts.budget_trial import run,choices
from scripts.run_budget_sweep import test_size
from scripts.run_budget_large import test_size as expanded_size
from voc_controller.state import State


def toy_model():
    items=[]
    for i in range(12):
        state=State(f'train{i}',f'Training question {i}',(1,2),(3,)*256,'reasoning '+str(i),'length',5632,42,0.,0.)
        items.append({'state':state.to_dict(),'observed':{0:[.4,.2],128:[.45,.35],512:[.7,.8],1536:[.75,1.2]}})
    model=fit(items,'counts',100.)
    model.update(risk=0.,widths={},confidence_threshold=.75,training_questions=[r['state']['question'] for r in items])
    return model


class BudgetSweepTests(unittest.TestCase):
    def test_budget_blind_ablation_has_no_budget_features_and_uses_same_caps(self):
        aware=toy_model();blind=dict(aware)
        state=State('test','Question?',(1,2),(3,)*256,'reasoning','length',5632,42,0.,0.)
        items=[{'state':state.to_dict(),'observed':{0:[.4,.2],128:[.45,.35],512:[.7,.8],1536:[.75,1.2]}} for _ in range(6)]
        blind.update(fit(items,'counts',100.,False))
        values=predictions(blind,state.to_dict())
        self.assertEqual(values[128],values[512]);self.assertEqual(values[512],values[1536])
        result=choices(aware,state,list(BUDGETS),blind)
        self.assertEqual(len(result),56)
        for policy in result.values():self.assertLessEqual(policy['budget'],policy['cap'])

    def test_gain_cost_tradeoff_and_hard_caps(self):
        values={0:{'delta_correctness':0.,'delta_tokens':0.},128:{'delta_correctness':.05,'delta_tokens':200},
                512:{'delta_correctness':.15,'delta_tokens':500},1536:{'delta_correctness':.18,'delta_tokens':1500}}
        self.assertEqual(choose(values,BUDGETS,1536,0),1536)
        self.assertEqual(choose(values,BUDGETS,1536,.1),512)
        self.assertEqual(choose(values,BUDGETS,1536,.8),0)
        self.assertEqual(choose(values,BUDGETS,128,0),128)
        self.assertEqual(choose(values,[0],1536,0),0)

    def test_runtime_planner_uses_time_only_and_never_adds_money(self):
        self.assertEqual(test_size(6000,4000)[0],20)
        self.assertEqual(test_size(3300,4000)[0],12)
        self.assertEqual(test_size(1000,4000)[0],0)
        self.assertEqual(expanded_size(30000,140),200)
        self.assertEqual(expanded_size(25000,140),150)
        self.assertEqual(expanded_size(16000,140),100)
        self.assertEqual(expanded_size(8000,140),50)
        self.assertEqual(expanded_size(1000,140),0)

    def test_frozen_fixture_trial_pairs_seeds_and_preserves_full_answers(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);data=root/'data.jsonl'
            data.write_text(json.dumps({'id':'fixture:test:1','question':'What is 2 + 2?','answer':'4','grader':'numeric_v2'})+'\n')
            config={'name':'budget-fixture','backend':'fixture','purpose':'fixture','answer_budget':4096,
                    'reasoning_budgets':[256],'seeds':[42],
                    'data':{'source':'jsonl','split':'test','partition':'all','path':str(data),'limit':None}}
            (root/'data.json').write_text(json.dumps(config))
            (root/'config.json').write_text(json.dumps({'run_config':'data.json','checkpoints':[256],
                'remaining_tokens':5632,'step_tokens':1536,'repeats':2,'actions':['STOP','CONTINUE']}))
            (root/'model.json').write_text(json.dumps(toy_model()))
            with contextlib.redirect_stdout(io.StringIO()):
                result=run(root/'config.json',root/'run','test',root/'model.json')
            self.assertEqual(result['status'],'complete');self.assertTrue(result['fixture_only'])
            states=[json.loads(l) for l in (root/'run/states.jsonl').read_text().splitlines()]
            outcomes=[json.loads(l) for l in (root/'run/rollouts.jsonl').read_text().splitlines()]
            self.assertEqual(len(outcomes),8);self.assertEqual(len(states[0]['policies']),32)
            for repeat in (0,1):
                self.assertEqual(len({r['seed'] for r in outcomes if r['repeat']==repeat}),1)
            for row in outcomes:
                self.assertTrue(row['correct']);self.assertLessEqual(len(row['answer']['token_ids']),4096)
                self.assertLessEqual(len(row['continuation']['token_ids']) if row['continuation'] else 0,row['budget'])
            for policy in states[0]['policies'].values():self.assertLessEqual(policy['budget'],policy['cap'])
            self.assertEqual(result['run_config']['answer_budget'],4096)


if __name__=='__main__':unittest.main()
