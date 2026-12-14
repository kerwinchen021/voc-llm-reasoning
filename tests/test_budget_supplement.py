import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

from scripts.audit_compare_study import digest
from scripts.budget_supplement import BANK,plan
from voc_controller.pipeline import read_jsonl


class BudgetSupplementTests(unittest.TestCase):
    def test_pooling_requires_registered_cohorts_and_exactly_identical_models(self):
        from scripts.analyze_budget_trial import require_supplement_pair
        primary={'status':'passed','test':{'questions':150},'test_role':'expanded-followup-primary',
                 'model_sha256':{'controller.json':'a','budget-blind.json':'b'},'training_questions':320}
        secondary={**primary,'test':{'questions':50},'test_role':'preplanned-budget-supplementary-tail50'}
        require_supplement_pair(primary,secondary)
        with self.assertRaisesRegex(ValueError,'identical'):
            require_supplement_pair(primary,{**secondary,'model_sha256':{'controller.json':'changed','budget-blind.json':'b'}})
        with self.assertRaisesRegex(ValueError,'registered'):
            require_supplement_pair(primary,{**secondary,'test':{'questions':150}})

    def fixture(self,root,n=150,status='complete'):
        models=root/'models';models.mkdir(exist_ok=True)
        for name in ('controller.json','budget-blind.json'):(models/name).write_text(json.dumps({'fixture_model':name}))
        hashes={name:digest(models/name) for name in ('controller.json','budget-blind.json')}
        frozen={'test_questions':n,'models':hashes,'bank_sha256':digest(BANK),
                'planned_ids_before_seed42_shuffle':[r['id'] for r in read_jsonl(BANK)[:n]]}
        content=(json.dumps(frozen,indent=2)+'\n').encode();(models/'frozen-evaluation-plan.json').write_bytes(content)
        manifest={'status':status,'purpose':'budget_evaluate','fixture_only':False,'wall_s':n*120.,
            'counts':{'states':n,'checkpoint_errors':0,'rollout_errors':0},
            'frozen_controller_sha256':hashes['controller.json'],'frozen_blind_sha256':hashes['budget-blind.json']}
        members={'frozen-evaluation-plan.json':content,'evaluation/manifest.json':json.dumps(manifest).encode(),
                 'completed.json':json.dumps({'status':'complete','test_questions':n}).encode(),
                 'evaluation/rollouts.jsonl':b'POISON: held-out outcomes must never be parsed by the planner'}
        with tarfile.open(root/'results.tar.gz','w:gz') as archive:
            for name,data in members.items():
                member=tarfile.TarInfo('outputs/budget-large-001/'+name);member.size=len(data)
                archive.addfile(member,io.BytesIO(data))
        return models

    def test_time_only_tail50_and_preserved_cumulative_guard(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);models=self.fixture(root)
            enough=plan(root,9500,models)
            self.assertTrue(enough['run']);self.assertFalse(enough['primary_scores_read'])
            self.assertEqual(enough['minimum_cloud_seconds'],9500)
            self.assertEqual(enough['planned_ids_before_seed42_shuffle'],[r['id'] for r in read_jsonl(BANK)[150:200]])
            self.assertFalse(plan(root,9499,models)['run'])
            (models/'controller.json').write_text('changed')
            with self.assertRaisesRegex(ValueError,'model bytes'):plan(root,9500,models)

    def test_no_extra_sampling_after200_or_an_incomplete_primary(self):
        for n,status in [(200,'complete'),(150,'interrupted')]:
            with tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);models=self.fixture(root,n,status)
                if status=='complete':self.assertFalse(plan(root,20000,models)['run'])
                else:
                    with self.assertRaisesRegex(ValueError,'incomplete'):plan(root,20000,models)


if __name__=='__main__':unittest.main()
