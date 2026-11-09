import unittest

from scripts.profile_full_budget import secondary_choices
from scripts.train_full_budget import validation_folds
from tests.test_budget_sweep import toy_model
from voc_controller.state import State


class FullBudgetSelectionTests(unittest.TestCase):
    def test_old_questions_are_fit_only_and_new_questions_are_held_out_once(self):
        items=[{'question_key':str(i)} for i in range(14)]
        folds=validation_folds(items,4)
        held=[i for fold in folds for i in fold]
        self.assertEqual(sorted(held),list(range(4,14)))
        self.assertEqual(len(held),len(set(held)))
        for fold in folds:
            self.assertTrue(set(range(4))<=set(range(14))-set(fold))
        with self.assertRaisesRegex(ValueError,'unique'):
            validation_folds([{'question_key':'same'}]*14,4)

    def test_secondary_grid_preserves_caps_without_replacing_primary_names(self):
        aware=toy_model();blind=toy_model()
        state=State('test','Unseen question',(1,2),(3,)*256,'reasoning','length',5632,42,0.,0.)
        selected=secondary_choices(aware,blind,state,[0,128,512,1536])
        self.assertEqual(len(selected),52)
        self.assertEqual(sum(n.startswith('FullBudgetVoC_') for n in selected),24)
        self.assertEqual(sum(n.startswith('FullBudgetBlind_') for n in selected),24)
        self.assertEqual(sum(n.startswith('FullBudgetConfidence_') for n in selected),4)
        for name,p in selected.items():
            self.assertLessEqual(p['budget'],p['cap']);self.assertGreaterEqual(p['controller_s'],0.)
        stopped=secondary_choices(aware,blind,state,[0])
        self.assertTrue(all(p['budget']==0 for p in stopped.values()))


if __name__=='__main__':unittest.main()
