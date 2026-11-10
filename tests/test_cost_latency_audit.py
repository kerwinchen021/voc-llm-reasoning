import copy
import unittest

from scripts.audit_cost_latency import verify_query
from scripts.measure_cost_latency import measured_batch
from voc_baseline.data import Problem
from voc_baseline.inference import FixtureBackend


class ResourceQueryAuditTests(unittest.TestCase):
    def fixture(self):
        cell={'policy':'Fixed_512','cap':512,'model_key':None,'batch_size':1,'configuration_id':'unit-only'}
        batch=measured_batch(FixtureBackend(),[Problem('fixture:1','What is 2 + 2?','4','numeric_v2')],
                             cell,{},'unit-only',0,lambda row:None)
        return cell,batch['queries'][0]

    def test_rejects_fixture_provenance(self):
        cell,query=self.fixture()
        with self.assertRaisesRegex(ValueError,'fixture mismatch'):verify_query(query,cell,{})

    def test_ledger_gate_rejects_changed_seed_prefix_token_count_and_missing_time(self):
        # Unit-only manipulation isolates the ledger gate; the full real-run
        # auditor separately requires CUDA/vLLM/source metadata and Git seals.
        cell,query=self.fixture();query['fixture_only']=False;query['action_record']['fixture_only']=False
        verify_query(query,cell,{})
        for change in ('seed','prefix','tokens','time','budget'):
            q=copy.deepcopy(query)
            if change=='seed':q['action_record']['seed']+=1
            if change=='prefix':q['action_record']['intervention_prefix_token_ids'].append(99)
            if change=='tokens':q['full_generated_tokens']+=1
            if change=='time':q['latency_seconds']=0
            if change=='budget':q['decision']['budget']=1536
            with self.subTest(change=change),self.assertRaises(ValueError):verify_query(q,cell,{})


if __name__=='__main__':unittest.main()
