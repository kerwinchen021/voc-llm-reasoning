import json
from pathlib import Path
import tempfile
import unittest

from scripts.audit_compare_study import digest
from scripts.resume_frozen_batch_study import prepare,WORKFLOW,FROZEN_FILES,ORCHESTRATION_FILES
from scripts.run_batch_study import test_size


class FrozenResumeTests(unittest.TestCase):
    def setup_case(self,base):
        root=base/'run';(root/'model').mkdir(parents=True);(root/'training').mkdir();(root/'timing16').mkdir()
        (base/'SOURCE_COMMIT').write_text('frozen\n')
        for n in FROZEN_FILES+ORCHESTRATION_FILES:
            (base/n).parent.mkdir(parents=True,exist_ok=True);(base/n).write_text('unchanged source\n')
        (root/'model/controller.json').write_text('{}\n');sha=digest(root/'model/controller.json')
        rows={'completed.json':{'status':'training_only_no_test_allowance','questions_per_configuration':0,'controller_sha256':sha},
            'TEST_SIZE_LOCK.json':test_size(2000.,1000.),'MODEL_FREEZE.json':{'any_heldout_generation_started':False,'controller_sha256':sha},
            'study-plan.json':{'prior_conservative_project_planning_usd':32.},'training/manifest.json':{'status':'complete'},
            'timing16/manifest.json':{'status':'complete','wall_s':2000.},'current_phase.json':{'phase':'timing16'}}
        for n,v in rows.items():(root/n).write_text(json.dumps(v)+'\n')
        (root/'exit_code.txt').write_text('0\n');(root/'finished_at.txt').write_text('original finish\n')
        plan={'controller_sha256':sha,'closed_initial_session_rounded_seconds':3600,
            'closed_initial_session_hourly_guard_usd':1.1,'prior_planning_usd':33.1,'provider_start_epoch':100,
            'provider_deadline_epoch':30100,'hourly_guard_usd':1.1,'verified_full_machine_usd_per_hour':.872,
            'project_total_limit_usd':45,'allowance_reset':False,'frozen_generator_commit':'frozen',
            'frozen_file_sha256':{n:digest(base/n) for n in FROZEN_FILES},
            'orchestration_file_sha256':{n:digest(base/n) for n in ORCHESTRATION_FILES}}
        return root,plan

    def test_frozen_resume_preserves_original_decision_without_mutating_it(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);root,plan=self.setup_case(base);before={n:(root/n).read_bytes() for n in WORKFLOW}
            seal=prepare(root,plan,27000.,base)
            self.assertEqual(seal['decision']['questions'],128)
            self.assertEqual(json.loads(seal['initial_workflow_verbatim']['TEST_SIZE_LOCK.json'])['questions'],0)
            self.assertEqual(before,{n:(root/n).read_bytes() for n in WORKFLOW})

    def test_existing_heldout_attempt_cannot_be_replaced(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);root,plan=self.setup_case(base);(root/'test').mkdir()
            with self.assertRaises(ValueError):prepare(root,plan,27000.,base)

    def test_model_and_source_mutations_are_rejected(self):
        for target in ('model/controller.json','scripts/measure_batch_voc.py'):
            with self.subTest(target=target),tempfile.TemporaryDirectory() as d:
                base=Path(d);root,plan=self.setup_case(base)
                ((root if target.startswith('model/') else base)/target).write_text('changed')
                with self.assertRaises(ValueError):prepare(root,plan,27000.,base)

    def test_prior_session_cannot_be_omitted_and_provider_budget_cannot_expand(self):
        for change in ({'prior_planning_usd':32.},{'provider_deadline_epoch':100000},{'allowance_reset':True}):
            with self.subTest(change=change),tempfile.TemporaryDirectory() as d:
                base=Path(d);root,plan=self.setup_case(base);plan.update(change)
                with self.assertRaises(ValueError):prepare(root,plan,27000.,base)

    def test_insufficient_time_does_not_start_partial_evaluation(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);root,plan=self.setup_case(base)
            with self.assertRaises(ValueError):prepare(root,plan,1000.,base)

    def test_source_manifest_cannot_omit_frozen_modules(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);root,plan=self.setup_case(base);plan['frozen_file_sha256'].clear()
            with self.assertRaises(ValueError):prepare(root,plan,27000.,base)

    def test_completed_heldout_run_cannot_be_disguised_as_training_only(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);root,plan=self.setup_case(base)
            row=json.loads((root/'completed.json').read_text());row.update(status='complete',questions_per_configuration=64)
            (root/'completed.json').write_text(json.dumps(row))
            with self.assertRaises(ValueError):prepare(root,plan,27000.,base)


if __name__=='__main__':unittest.main()
