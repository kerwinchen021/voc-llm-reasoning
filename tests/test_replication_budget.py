import json,unittest
from scripts.advantage_replication_design import guard,PARENT
from scripts.gcloud_detached_adapter import is_detached_study

class ReplicationBudgetTests(unittest.TestCase):
 def test_remaining_cap_carries_full_closed_A64_account(self):
  prior=json.loads((PARENT/'FINAL_ALLOCATION.json').read_text())['closed_cumulative_conservative_planning_usd']
  budget=guard(prior,1.1)
  self.assertEqual(budget['provider_seconds_limit'],9000)
  self.assertEqual(budget['guest_seconds_limit'],8400)
  self.assertLess(budget['worst_cumulative_planning_usd'],70.)
  self.assertFalse(budget['allowance_reset'])
  with self.assertRaises(ValueError):guard(0.,1.1)

 def test_replication_uses_detached_transport(self):
  self.assertTrue(is_detached_study('sudo env VOC_DEADLINE_EPOCH=1794500000 bash /opt/rep/scripts/gcp_advantage_replication_vm.sh'))

if __name__=='__main__':unittest.main()
