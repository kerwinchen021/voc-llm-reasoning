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

    def test_hard_preemption_is_counted_without_inventing_successful_exit(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory=self.fixture(Path(temporary)/'session','2026-11-09T20:00:00Z',
                                   '2026-11-09T20:01:00Z',21737)
            (directory/'ssh_exit_code.txt').unlink()
            path=directory/'instance_before.json';before=json.loads(path.read_text())
            before['selfLink']='https://fixture.invalid/instances/fixture-vm'
            path.write_text(json.dumps(before))
            evidence={'operationType':'compute.instances.preempted','status':'DONE',
                'targetLink':before['selfLink'],'targetId':before['id'],
                'insertTime':'2026-11-09T20:00:59Z'}
            path=directory/'cloud_operations.json';path.write_text(json.dumps([evidence]))
            report=audit([directory])
            self.assertEqual(report['cumulative_current_round_rounded_seconds'],21797)
            self.assertIsNone(report['sessions'][0]['guest_exit_code'])
            evidence['targetId']='wrong';path.write_text(json.dumps([evidence]))
            with self.assertRaisesRegex(ValueError,'preemption evidence'):audit([directory])

    def test_transport_loss_keeps_exit_unknown_and_does_not_reset_allocation(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory=self.fixture(Path(temporary)/'session','2026-11-09T20:00:00Z',
                                   '2026-11-09T20:01:00Z',21737)
            (directory/'ssh_exit_code.txt').unlink()
            event={'reason':'cloud_shell_transport_interruption','parent_exit_status_known':False,
                'instance_id':'fixture-id','session_start':'2026-11-09T20:00:00Z',
                'observed_at_utc':'2026-11-09T20:00:50Z'}
            path=directory/'transport_interruption.json';path.write_text(json.dumps(event))
            report=audit([directory]);self.assertEqual(report['cumulative_current_round_rounded_seconds'],21797)
            self.assertIsNone(report['sessions'][0]['guest_exit_code'])
            event['parent_exit_status_known']=True;path.write_text(json.dumps(event))
            with self.assertRaisesRegex(ValueError,'transport-interruption'):audit([directory])

    def test_pre_collection_control_failure_is_not_a_successful_guest_exit(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory=self.fixture(Path(temporary)/'session','2026-11-09T20:00:00Z',
                                   '2026-11-09T20:01:00Z',21737)
            (directory/'ssh_exit_code.txt').unlink()
            event={'scope':'observed_local_control_exit','guest_exit_status_known':False,
                   'control_exit_code':2,'instance_id':'fixture-id','session_start':'2026-11-09T20:00:00Z',
                   'observed_at_utc':'2026-11-09T20:01:01Z'}
            path=directory/'observed_control_exit.json';path.write_text(json.dumps(event))
            report=audit([directory]);self.assertEqual(report['cumulative_current_round_rounded_seconds'],21797)
            self.assertIsNone(report['sessions'][0]['guest_exit_code'])
            self.assertEqual(report['sessions'][0]['observed_control_exit_code'],2)
            event['control_exit_code']=0;path.write_text(json.dumps(event))
            with self.assertRaisesRegex(ValueError,'control-failure'):audit([directory])

    def test_new_total_allowance_keeps_prior_spend_and_requires_explicit_authorization(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory=self.fixture(Path(temporary)/'session','2026-11-10T08:00:00Z',
                                   '2026-11-10T08:01:00Z',21737)
            path=directory/'budget_ledger.json';ledger=json.loads(path.read_text())
            ledger.update(project_total_limit_usd=35,cumulative_current_round_seconds_ceiling=79200,
                          this_session_max_seconds=79200-21737-120)
            path.write_text(json.dumps(ledger))
            with self.assertRaisesRegex(ValueError,'Unrecognized'):audit([directory])
            report=audit([directory],project_limit_usd=35)
            self.assertEqual(report['cumulative_current_round_rounded_seconds'],21797)
            self.assertEqual(report['cumulative_seconds_ceiling'],79200)
            self.assertEqual(report['project_limit_usd'],35)
            self.assertFalse(report['promotional_credit_balance_verified'])
            ledger.update(project_total_limit_usd=45,cumulative_current_round_seconds_ceiling=115200,
                          this_session_max_seconds=115200-21737-120)
            path.write_text(json.dumps(ledger))
            with self.assertRaisesRegex(ValueError,'Unrecognized'):audit([directory],project_limit_usd=35)
            report=audit([directory],project_limit_usd=45)
            self.assertEqual(report['cumulative_current_round_rounded_seconds'],21797)
            self.assertEqual(report['cumulative_seconds_ceiling'],115200)


if __name__=='__main__':unittest.main()
