import unittest
from unittest.mock import patch

from scripts.train_crossfit_controller import question_folds,select_action,out_of_fold
from voc_controller.gain_model import GainCostController


class CrossfitControllerTests(unittest.TestCase):
    def test_question_folds_are_disjoint_exhaustive_and_order_independent(self):
        items=[{'state':{'question':f'question {i}'}} for i in range(20)]
        folds=question_folds(items,5,'outer')
        self.assertEqual(sorted(i for fold in folds for i in fold),list(range(20)))
        reverse=list(reversed(items));other=question_folds(reverse,5,'outer')
        self.assertEqual([{items[i]['state']['question'] for i in f} for f in folds],
                         [{reverse[i]['state']['question'] for i in f} for f in other])

    def test_price_increases_cannot_raise_fixed_predicted_cost(self):
        values={'STOP':{'probability':.7,'tokens':100},'CONTINUE':{'probability':.8,'tokens':500},
                'VERIFY':{'probability':.85,'tokens':700},'RESTART':{'probability':.9,'tokens':1000}}
        widths={'STOP':.1,'CONTINUE':0,'VERIFY':.1,'RESTART':.1}
        selected=[select_action(values,widths,.25,p) for p in (0,.05,.1,.2,.4,.8,2)]
        costs=[values[a]['tokens'] for a in selected]
        self.assertTrue(all(a>=b for a,b in zip(costs,costs[1:])))
        self.assertGreater(len(set(selected)),1)

    def test_each_oof_prediction_excludes_its_question_from_fitting(self):
        items=[{'state':{'question':f'question {i}'},'partition':'validation'} for i in range(20)]
        def fit(rows,family,alpha):
            self.assertTrue(all(r['partition']=='train' for r in rows))
            return {'fitted':{r['state']['question'] for r in rows}}
        def infer(artifact,rows):
            self.assertFalse(artifact['fitted'] & {r['state']['question'] for r in rows})
            return [{'held_question':r['state']['question']} for r in rows]
        with patch('scripts.train_crossfit_controller.fit_heads',side_effect=fit),patch(
                'scripts.train_crossfit_controller.predict',side_effect=infer):
            result=out_of_fold(items,'text',100,5)
        self.assertEqual([p['held_question'] for p in result],[r['state']['question'] for r in items])

    def test_training_selector_matches_existing_deployment_rule(self):
        values={'STOP':{'probability':.7,'tokens':100},'CONTINUE':{'probability':.8,'tokens':500},
                'RESTART':{'probability':.9,'tokens':1000}}
        widths={'STOP':.1,'CONTINUE':0,'RESTART':.3}
        model=GainCostController.__new__(GainCostController)
        for penalty in (0,.05,.1,.2,.4,.8):
            model.artifact={'family':'gain_cost_v1','fallback':'CONTINUE','risk_multiplier':.25,'risk_width':widths}
            model.predictions=lambda state,allowed:{a:{'mean':p['probability']-penalty*p['tokens']/1024} for a,p in values.items()}
            chosen,_=model.choose(None,list(values))
            self.assertEqual(chosen,select_action(values,widths,.25,penalty))


if __name__=='__main__':unittest.main()
