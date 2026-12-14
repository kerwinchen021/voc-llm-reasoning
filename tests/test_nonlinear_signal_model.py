import json
import unittest

import numpy as np

from scripts import nonlinear_signal_model as model


class NonlinearSignalTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(47)
        self.x = rng.normal(size=(80, 5))
        self.hidden = rng.normal(size=(80, 7))
        self.y = rng.uniform(size=(80, 12))
        self.xhold = rng.normal(size=(13, 5))
        self.hhold = rng.normal(size=(13, 7))

    def test_forest_json_roundtrip_matches_reference_estimator(self):
        from sklearn.ensemble import RandomForestRegressor
        candidate = dict(mode="numeric_forest", max_depth=4, min_samples_leaf=8)
        head = model.fit_candidate(self.x, self.hidden, self.y, candidate, seed=31)
        restored = json.loads(json.dumps(head, allow_nan=False))
        reference = RandomForestRegressor(n_estimators=128, max_depth=4, min_samples_leaf=8,
                                          max_features=1.0, random_state=31, n_jobs=1).fit(self.x, self.y)
        np.testing.assert_allclose(model.forest_raw(restored, self.xhold), reference.predict(self.xhold), atol=1e-14)

    def test_rbf_serialization_matches_reference_kernel_ridge(self):
        from sklearn.kernel_ridge import KernelRidge
        candidate = dict(mode="hidden_numeric_rbf", alpha=1.0, gamma=1.0)
        head = json.loads(json.dumps(model.fit_candidate(self.x, self.hidden, self.y, candidate)))
        z = model.rbf_design(head, self.x, self.hidden)
        zh = model.rbf_design(head, self.xhold, self.hhold)
        reference = KernelRidge(alpha=1.0, kernel="rbf", gamma=1.0).fit(z, self.y-self.y.mean(0))
        expected = reference.predict(zh) + self.y.mean(0)
        actual = model.rbf_kernel(zh, np.asarray(head["training_design"]), 1.0) @ np.asarray(head["dual"]) + head["mean"]
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        before = json.dumps(head, sort_keys=True)
        model.predict_candidate(head, self.xhold*100, self.hhold*100)
        self.assertEqual(before, json.dumps(head, sort_keys=True), "Held-out data mutated fitted transforms")

    def test_duplicate_questions_and_extra_gold_are_rejected(self):
        with self.assertRaisesRegex(Exception, "unique"):
            model.train([dict(id="a"), dict(id="a")], np.zeros((2, 7)), {"a":"1"}, {})
        with self.assertRaisesRegex(Exception, "only this training roster"):
            model.train([dict(id="a")], np.zeros((1, 7)), {"a":"1", "validation":"2"}, {})

    def test_ties_select_constant(self):
        constant = dict(mode="constant", alpha=0.0)
        config = dict(candidates=[dict(mode="numeric", alpha=100.0), constant])
        chosen, _ = model.select(self.x[:8], self.hidden[:8], np.zeros((8, 12)), np.zeros((8, 3)), config, 47, 2)
        self.assertEqual(chosen, constant)


if __name__ == "__main__":
    unittest.main()
