import json
from pathlib import Path
import tempfile
import unittest

from scripts.audit_budget_allocation import audit


class BudgetAllocationTests(unittest.TestCase):
    def fixture(self,directory,start,stop,prior,exit_code=0):
        directory.mkdir()
        before={'name':'fixture-vm','zone':'fixture-zone','id':'fixture-id','status':'RUNNING','lastStartTimestamp':start,
                'private_ip':'PRIVATE-SENTINEL','billing_account':'PRIVATE-SENTINEL'}
        after={**before,'status':'TERMINATED','lastStopTimestamp':stop}
        ledger={'used_gpu_seconds_before_this_session':prior,'cumulative_current_round_seconds_ceiling':61200,
                'project_total_limit_usd':30,'this_session_max_seconds':61200-prior-120}
        for name,value in [('instance_before',before),('instance_after',after),('budget_ledger',ledger)]:
            (directory/(name+'.json')).write_text(json.dumps(value))
        (directory/'ssh_exit_code.txt').write_text(str(exit_code));return directory

    def test_rounds_each_session_counts_failed_runs_and_exports_no_private_fields(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            first=self.fixture(root/'first','2026-11-09T20:00:00Z','2026-11-09T20:00:01.1Z',21737,1)
            second=self.fixture(root/'second','2026-11-09T20:01:00Z','2026-11-09T20:01:02.1Z',21739)
            report=audit([first,second])
            self.assertEqual(report['cumulative_current_round_rounded_seconds'],21742)
            self.assertEqual(report['sessions'][0]['guest_exit_code'],1)
            self.assertNotIn('PRIVATE-SENTINEL',json.dumps(report))
            self.assertTrue(report['not_an_invoice'])

    def test_rejects_running_vm_reset_overlap_and_exceeded_budget(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            first=self.fixture(root/'first','2026-11-09T20:00:00Z','2026-11-09T20:00:01Z',21737)
            second=self.fixture(root/'second','2026-11-09T19:59:00Z','2026-11-09T20:00:00Z',21738)
            with self.assertRaisesRegex(ValueError,'overlapping'):audit([first,second])
            path=first/'instance_after.json';after=json.loads(path.read_text());after['status']='RUNNING'
            path.write_text(json.dumps(after))
            with self.assertRaisesRegex(ValueError,'Incomplete'):audit([first])
            after['status']='TERMINATED';path.write_text(json.dumps(after))
            path=first/'budget_ledger.json';ledger=json.loads(path.read_text())
            ledger['used_gpu_seconds_before_this_session']=0;path.write_text(json.dumps(ledger))
            with self.assertRaisesRegex(ValueError,'reset'):audit([first])
            ledger['used_gpu_seconds_before_this_session']=21737;ledger['this_session_max_seconds']=-1
            path.write_text(json.dumps(ledger))
            with self.assertRaisesRegex(ValueError,'exceeds'):audit([first])


if __name__=='__main__':unittest.main()
