import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from scripts.gain_extension import choose_extension_count, plan


class ExtensionPlanningTests(unittest.TestCase):
    def test_runtime_boundaries_and_no_feasible_cohort(self):
        for seconds,count in ((5550,150),(5549.9,100),(4300,100),(4299.9,50),(3050,50),(3049.9,0)):
            self.assertEqual(choose_extension_count(1000,seconds),count)
        with self.assertRaises(ValueError):choose_extension_count(float('nan'),5000)

    def test_planner_only_reads_sealed_metadata_never_outcomes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            freeze={'models':{'model.json':'a'*64}}
            freeze_raw=json.dumps(freeze).encode()
            seal={'models':freeze['models'],'frozen_policy_registry_sha256':hashlib.sha256(freeze_raw).hexdigest(),
                  'executed_package_source_sha256':'source','primary_test_ids':[str(i) for i in range(50)],
                  'reserved_extension_ids_in_order':[str(i) for i in range(50,200)],
                  'self_assessment_protocol':{'sha256':'meta'}}
            seal_file=root/'seal.json';seal_file.write_text(json.dumps(seal))
            manifest={'purpose':'compare','status':'complete','fixture_only':False,
                      'counts':{'states':50,'checkpoint_errors':0,'rollout_errors':0},
                      'dataset':{'ids':seal['primary_test_ids']},'source_sha256':'source',
                      'frozen_models':{'candidate':{'sha256':'a'*64},'SelfAssess_lambda_0.1':seal['self_assessment_protocol']},
                      'comparison_wall_s':1000}
            files={'completed.json':json.dumps({'status':'complete','test_questions':50}).encode(),
                   'frozen_policy_registry.json':freeze_raw,'models/registry.json':freeze_raw,
                   'comparison/manifest.json':json.dumps(manifest).encode(),
                   'comparison/states.jsonl':b'Forbidden test outcomes',
                   'comparison/rollouts.jsonl':b'Forbidden test outcomes',
                   'comparison/summary.json':b'Forbidden test scores'}
            with tarfile.open(root/'results.tar.gz','w:gz') as archive:
                for name,content in files.items():
                    info=tarfile.TarInfo('outputs/gain-study-001/'+name);info.size=len(content)
                    archive.addfile(info,io.BytesIO(content))
            original=tarfile.TarFile.extractfile;read=[]
            def guarded(archive,name):
                if name.endswith(('states.jsonl','rollouts.jsonl','summary.json')):
                    raise AssertionError('Planner attempted to read test outcomes')
                read.append(name);return original(archive,name)
            with patch.object(tarfile.TarFile,'extractfile',guarded):
                result=plan(root,5550,seal_file)
            self.assertEqual(result['questions'],150)
            self.assertEqual(result['test_ids_in_bank_order'],seal['reserved_extension_ids_in_order'])
            self.assertFalse(result['test_scores_read'])
            self.assertEqual(len(read),4)
            seal['models']={'model.json':'changed'};seal_file.write_text(json.dumps(seal))
            with self.assertRaisesRegex(ValueError,'seal changed'):plan(root,5550,seal_file)


if __name__=='__main__':unittest.main()
