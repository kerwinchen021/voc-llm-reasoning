import unittest

from scripts import train_anchor_budget as shared
from scripts import train_action_anchor_budget as separate
from voc_controller.state import State


class AnchorBudgetTests(unittest.TestCase):
    def test_uncertain_small_gain_keeps_the_strong_512_anchor(self):
        values={0:{'delta_correctness':0.,'delta_tokens':0.},
                128:{'delta_correctness':.1,'delta_tokens':200.},
                512:{'delta_correctness':.2,'delta_tokens':500.},
                1536:{'delta_correctness':.3,'delta_tokens':1500.}}
        for module in (shared,separate):
            self.assertEqual(module.choose(values,[0,128,512,1536],1536,.1,.1,{'1536':.5}),512)
            self.assertEqual(module.choose(values,[0,128,512,1536],1536,0.,0.,{}),1536)
            self.assertEqual(module.choose(values,[0,128,512,1536],1536,.8,0.,{}),0)
            self.assertIn(module.choose(values,[0,128,512,1536],128,.1,0.,{}),(0,128))
            self.assertEqual(module.choose(values,[0,128,512,1536],1536,0.,0.,{},True),512)

    def test_equal_utility_is_not_a_reason_to_leave_the_anchor(self):
        values={b:{'delta_correctness':0.,'delta_tokens':0.} for b in (0,128,512,1536)}
        self.assertEqual(shared.choose(values,list(values),1536,.1,0.,{}),512)
        self.assertEqual(shared.choose(values,[0],1536,.1,0.,{}),0)

    def test_old_groups_are_never_outer_validation_questions(self):
        items=[{'question_key':str(i)} for i in range(20)]
        held=[i for fold in shared.folds(items,5,3) for i in fold]
        self.assertEqual(sorted(held),list(range(5,20)))
        self.assertEqual(len(held),len(set(held)))
        with self.assertRaisesRegex(ValueError,'Duplicate'):shared.folds([{'question_key':'same'}]*20,5,3)

    def test_many_512_labels_cannot_shift_other_actions_intercepts(self):
        items=[]
        for i in range(30):
            state=State(str(i),'Training problem '+str(i),(1,2),(3,)*256,'Some reasoning','length',5632,42,0.,0.)
            observed={0:[.5,.4],512:[1.,1.1]}
            if i<6:observed.update({128:[.5,.5],1536:[1.,2.]})
            items.append({'state':state.to_dict(),'observed':observed})
        model=separate.fit(items,'counts',1000.)
        prediction=separate.predict(model,items[0]['state'])
        self.assertEqual(model['training_rows_per_budget'],{'128':6,'512':30,'1536':6})
        self.assertAlmostEqual(prediction[128]['delta_correctness'],0.,places=10)
        self.assertAlmostEqual(prediction[512]['delta_correctness'],.5,places=10)
        self.assertAlmostEqual(prediction[1536]['delta_correctness'],.5,places=10)
        self.assertAlmostEqual(prediction[128]['delta_tokens'],.1*1024,places=8)


if __name__=='__main__':unittest.main()
