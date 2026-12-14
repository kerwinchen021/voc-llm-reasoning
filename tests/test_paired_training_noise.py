import json
from pathlib import Path
import tempfile
import unittest

from scripts.diagnose_paired_training import analyze, paired_noise


class PairedTrainingNoiseTests(unittest.TestCase):
    def test_seed_coupling_can_remove_or_increase_variance(self):
        same = paired_noise([0, 1, 0, 1], [0, 1, 0, 1])
        opposite = paired_noise([0, 1, 0, 1], [1, 0, 1, 0])
        self.assertEqual(same['paired_variance_of_mean_contrast'], 0)
        self.assertGreater(same['hypothetical_independent_variance_of_mean_contrast'], 0)
        self.assertAlmostEqual(opposite['paired_variance_of_mean_contrast'],
                               2*opposite['hypothetical_independent_variance_of_mean_contrast'])

    def test_comparison_rejected_without_any_outcome_files(self):
        with tempfile.TemporaryDirectory() as path:
            (Path(path)/'manifest.json').write_text(json.dumps({'purpose': 'compare'}))
            with self.assertRaisesRegex(ValueError, 'Refuse held-out'):
                analyze(path)


if __name__ == '__main__':
    unittest.main()
