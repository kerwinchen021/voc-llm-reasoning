import unittest
from scripts.collect_joint_v2 import context_plans,requested_actions
from scripts.joint_actions_v2 import ACTION_IDS


class JointV2CollectionPlanTests(unittest.TestCase):
    def test_every_eligible_action_has_four_uniform_labels_without_mixed_label_duplication(self):
        plans=context_plans(3)
        self.assertEqual(len(plans),38);self.assertEqual(len(set(plans)),38)
        for action in ACTION_IDS:
            repeats=[r for kind,target,r in plans if kind=='uniform' and target==action]
            self.assertEqual(sorted(repeats),[0,1,2,3])
        for kind,target,repeat in plans:
            requested=requested_actions(kind,target,repeat,3)
            self.assertEqual(len(requested),8);self.assertTrue(set(requested)<=set(ACTION_IDS))
            self.assertEqual(requested,requested_actions(kind,target,repeat,3))


if __name__=='__main__':unittest.main()
