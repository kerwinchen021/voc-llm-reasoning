"""Boundaries that protect the meaning of prefix-only direct supervision."""
import unittest

import numpy as np

from scripts.text_signal_model import direct_targets, documents


class TextSignalTest(unittest.TestCase):
    def test_future_fields_do_not_enter_features(self):
        row = dict(question="one plus two", prefix_text="Let us compute", final_text="SECRET", answer="SECRET", rollouts=["SECRET"])
        text = documents([row])[0]
        self.assertNotIn("SECRET", text)
        changed = dict(row, final_text="other", answer="other", rollouts=["other"])
        self.assertEqual(documents([row]), documents([changed]))

    def test_contrast_preserves_rescue_and_spoil_sign(self):
        correct = np.asarray([[[0, 1, 0], [1, 1, 0]]], float)
        tokens = np.asarray([[[10, 20, 30], [30, 40, 50]]], float)
        target = direct_targets(correct, tokens)
        np.testing.assert_allclose(target, [[.5, -.5, 20/1024, 30/1024, 40/1024]])


if __name__ == "__main__":
    unittest.main()
