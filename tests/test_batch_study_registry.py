import hashlib
import json
from pathlib import Path
import unittest

from scripts.run_batch_study import test_size as choose_test_size


class BatchStudyRegistryTests(unittest.TestCase):
    def test_size_is_locked_from_training_timing_and_never_exceeds_remaining(self):
        for remaining in (0,1199,3000,6200,7200,9200,20000):
            plan=choose_test_size(800.,remaining)
            self.assertIn(plan['questions'],(0,64,96,128))
            if plan['questions']:
                self.assertLessEqual(plan['estimates_seconds'][plan['questions']],remaining)
        self.assertEqual(choose_test_size(800,9200)['questions'],128)
        self.assertEqual(choose_test_size(800,6200)['questions'],64)

    def test_frozen_training_and_test_questions_are_disjoint_and_hashes_match(self):
        root=Path('examples/cohorts/batch-voc-20261110');registry=json.loads((root/'manifest.json').read_text())
        sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
        for name,value in registry['cohort_sha256'].items():self.assertEqual(sha(root/name),value)
        for name,value in registry['config_sha256'].items():self.assertEqual(sha(Path(name)),value)
        def keys(name):return {' '.join(json.loads(line)['question'].split()) for line in (root/(name+'.jsonl')).read_text().splitlines()}
        old={r['question_key'] for r in json.loads(Path('artifacts/batch-voc-20261110/old-training-items.json').read_text())['items']}
        self.assertEqual(len(keys('train64')),64);self.assertEqual(len(keys('test128')),128)
        self.assertFalse((old|keys('train64'))&keys('test128'))
        self.assertTrue(keys('test64')<keys('test96')<keys('test128'))

    def test_original_solver_package_bytes_remain_frozen(self):
        h=hashlib.sha256()
        for package in ('voc_controller','voc_baseline'):
            for p in sorted(Path(package).glob('*.py')):h.update(p.name.encode()+p.read_bytes())
        self.assertEqual(h.hexdigest(),'6942cb5a2ed975e819e4248862a4373b5b727017eaee0f283d173a10a508dfe7')


if __name__=='__main__':unittest.main()
