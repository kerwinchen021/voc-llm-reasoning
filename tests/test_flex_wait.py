import json
import unittest
from scripts.wait_flex_instance import wait


class FlexWaitTests(unittest.TestCase):
    def test_pending_is_never_written_as_running_allocation(self):
        now=[0.];saved=[];rows=iter([{'status':'PROVISIONING'},{'status':'PENDING'},
            {'status':'RUNNING','lastStartTimestamp':'2026-11-10T19:00:00Z'}])
        observations=wait(lambda:json.dumps(next(rows)).encode(),saved.append,100,
            now=lambda:now[0],sleep=lambda n:now.__setitem__(0,now[0]+n))
        self.assertEqual(len(saved),1);self.assertEqual(json.loads(saved[0])['status'],'RUNNING')
        self.assertEqual([r['status'] for r in observations],['PROVISIONING','PENDING','RUNNING'])

    def test_expiry_and_invalid_running_metadata_do_not_claim_allocation(self):
        now=[0.];saved=[]
        with self.assertRaises(TimeoutError):
            wait(lambda:b'{"status":"PENDING"}',saved.append,16,
                now=lambda:now[0],sleep=lambda n:now.__setitem__(0,now[0]+n))
        self.assertEqual(saved,[])
        with self.assertRaises(ValueError):wait(lambda:b'{"status":"RUNNING"}',saved.append,10)
        with self.assertRaises(RuntimeError):wait(lambda:b'{"status":"TERMINATED"}',saved.append,10)


if __name__=='__main__':unittest.main()
