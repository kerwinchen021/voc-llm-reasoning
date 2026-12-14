import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.audit_migrated_allocations import combine
from tests import test_budget_allocation as allocation_fixtures


class MigratedAllocationTests(unittest.TestCase):
    def hardware(self,directory,kind):
        for name in ('instance_before.json','instance_after.json'):
            p=directory/name;r=json.loads(p.read_text())
            if kind=='t4':
                r.update(name='toy-t4',id='toy-one',zone='zones/us-east4-a',machineType='machineTypes/n1-standard-4',
                    guestAccelerators=[{'acceleratorCount':1,'acceleratorType':'types/nvidia-tesla-t4'}])
            else:
                r.update(name='toy-l4',id='toy-two',zone='zones/us-east1-d',machineType='machineTypes/g2-standard-4',
                    guestAccelerators=[{'acceleratorCount':1,'acceleratorType':'types/nvidia-l4'}])
            p.write_text(json.dumps(r))

    def test_migration_counts_failed_allocated_time_without_reset_or_private_export(self):
        fixture=allocation_fixtures.BudgetAllocationTests().fixture
        with TemporaryDirectory() as d:
            a=fixture(Path(d)/'a','2026-11-10T10:00:00Z','2026-11-10T10:00:01.1Z',21737,1)
            b=fixture(Path(d)/'b','2026-11-10T11:00:00Z','2026-11-10T11:00:02.1Z',21739)
            self.hardware(a,'t4');self.hardware(b,'l4');r=combine([a,b])
            self.assertEqual(r['cumulative_current_round_rounded_seconds'],21742)
            self.assertEqual(r['sessions'][1]['allocation_identity_index'],1)
            self.assertNotIn('PRIVATE-SENTINEL',json.dumps(r));self.assertNotIn('toy-two',json.dumps(r))
            p=b/'budget_ledger.json';v=json.loads(p.read_text());v['used_gpu_seconds_before_this_session']=0;p.write_text(json.dumps(v))
            with self.assertRaisesRegex(ValueError,'reset'):combine([a,b])

    def test_different_identity_cannot_hide_overlapping_allocations(self):
        fixture=allocation_fixtures.BudgetAllocationTests().fixture
        with TemporaryDirectory() as d:
            a=fixture(Path(d)/'a','2026-11-10T10:00:00Z','2026-11-10T10:01:00Z',21737)
            b=fixture(Path(d)/'b','2026-11-10T10:00:59Z','2026-11-10T10:02:00Z',21797)
            self.hardware(a,'t4');self.hardware(b,'l4')
            with self.assertRaisesRegex(ValueError,'overlap'):combine([a,b])


if __name__=='__main__':unittest.main()
