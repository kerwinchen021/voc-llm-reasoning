import copy
import unittest

from scripts.pool_gain_comparisons import compatible


class PoolIntegrityTests(unittest.TestCase):
    def test_pool_requires_identical_frozen_protocol_and_unique_questions(self):
        metadata={'source_sha256':'fixed','model':{'revision':'fixed'},'frozen_models':{'a':{'sha256':'frozen'}},
                  'graders':['numeric_v2'],'verification_protocol':2,'downstream_policy':'one decision',
                  'settings':dict.fromkeys(('checkpoints','remaining_budgets','remaining_tokens','step_tokens','actions','repeats'),2),
                  'run_config':dict.fromkeys(('backend','model','sampling','reasoning_budgets','answer_budget','seeds','purpose'),'fixed')}
        compatible(metadata,copy.deepcopy(metadata),['one'],['two'])
        with self.assertRaisesRegex(ValueError,'overlapping'):compatible(metadata,metadata,['one'],['one'])
        altered=copy.deepcopy(metadata);altered['frozen_models']['a']['sha256']='changed'
        with self.assertRaisesRegex(ValueError,'frozen_models'):compatible(metadata,altered,['one'],['two'])
        altered=copy.deepcopy(metadata);altered['settings']['repeats']=4
        with self.assertRaisesRegex(ValueError,'repeats'):compatible(metadata,altered,['one'],['two'])
        altered=copy.deepcopy(metadata);altered['run_config']['sampling']='changed'
        with self.assertRaisesRegex(ValueError,'sampling'):compatible(metadata,altered,['one'],['two'])


if __name__=='__main__':unittest.main()
