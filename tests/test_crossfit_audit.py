import copy
import unittest

from scripts.audit_crossfit_training import check_folds
from scripts.train_crossfit_controller import question_folds
from voc_controller.train_gain import PENALTIES


class CrossfitAuditTests(unittest.TestCase):
    def fixture(self):
        items=[{'state_id':str(i),'state':{'question':f'question {i}'}} for i in range(20)]
        folds=question_folds(items,5,'outer');reports=[];choices=[]
        for n,held in enumerate(folds):
            reports.append({'fold':n,'held_ids':[str(i) for i in held],
                'fit_ids':[str(i) for i in range(20) if i not in held]})
            choices.extend({'state_id':str(i),'penalty':p,'outer_fold':n} for i in held for p in PENALTIES)
        return items,{'questions':20,'outer_folds':reports},choices

    def test_rejects_outer_fold_leakage(self):
        items,report,choices=self.fixture()
        self.assertEqual(check_folds(items,report,choices),120)
        bad=copy.deepcopy(report)
        bad['outer_folds'][0]['fit_ids'].append(bad['outer_folds'][0]['held_ids'][0])
        with self.assertRaises(ValueError):check_folds(items,bad,choices)

    def test_rejects_missing_duplicate_or_wrong_fold_decision(self):
        items,report,choices=self.fixture()
        variants=[choices[:-1],choices[:-1]+[choices[0]]]
        wrong=copy.deepcopy(choices);wrong[0]['outer_fold']=(wrong[0]['outer_fold']+1)%5
        variants.append(wrong)
        for changed in variants:
            with self.subTest(changed=changed[0]):
                with self.assertRaises(ValueError):check_folds(items,report,changed)


if __name__=='__main__':unittest.main()
