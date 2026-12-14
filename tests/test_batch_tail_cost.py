import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from scripts.batch_tail_cost import features, predict, fit, reference_indices, TAIL_FIELDS
from scripts.batch_tail_allocator import plan, candidate_plans, load_models
from scripts.audit_compare_study import digest
from scripts.joint_actions_v2 import ACTION_IDS, RESOURCE_FIELDS
from voc_controller.state import State


def values(n=2, stop_probability=.8):
    return [{a: {'probability': stop_probability if a == 'STOP' else .8 if a == 'CONTINUE512' else .1,
        'action_tokens': 100. if a == 'STOP' else 500. if a == 'CONTINUE512' else 1000.,
        'submitted_tokens': 100., 'inference_calls': 1 if a == 'STOP' else 2,
        'tool_calls': int(a == 'VERIFY512')} for a in ACTION_IDS} for _ in range(n)]


def model(family='legacy'):
    fields = RESOURCE_FIELDS if family == 'legacy' else TAIL_FIELDS
    wall = np.zeros(len(fields)); wall[0] = 1.; wall[1:3] = 1.
    return {'schema': 'batch_tail_cost_v1', 'feature_family': family, 'feature_fields': list(fields),
        'heads': {'action_wall_seconds': wall.tolist(),
            'action_mean_latency_seconds': (wall*.5).tolist()}}


def states(n=2):
    return [State(str(i), 'Two plus two?', (1,), (2,)*256, '2+2=4', 'length', 5632, 42, 0., 0.) for i in range(n)]


class BatchTailCostTests(unittest.TestCase):
    def test_wrong_value_and_physical_cost_model_pair_is_rejected(self):
        with TemporaryDirectory() as directory:
            value, cost = (Path(directory)/name for name in ('value.json', 'cost.json'))
            value.write_text('{"name":"original"}\n')
            cost.write_text(json.dumps({**model(), 'value_model_sha256': digest(value)}))
            self.assertEqual(load_models(value, cost)[0]['name'], 'original')
            value.write_text('{"name":"changed"}\n')
            with self.assertRaisesRegex(ValueError, 'different value model'): load_models(value, cost)

    def test_tail_features_track_action_interactions_without_future_tokens(self):
        v = values(); plans = np.array([[0, 5], [2, 2]], np.int8)
        x = features(v, plans)
        self.assertEqual(x.shape, (2, len(TAIL_FIELDS)))
        self.assertAlmostEqual(x[0, TAIL_FIELDS.index('stop_restart_interaction')], .25)
        self.assertEqual(x[1, TAIL_FIELDS.index('stop_restart_interaction')], 0.)
        self.assertTrue(np.isfinite(x).all())
        # Unused answer-like fields cannot influence causal predictions.
        v[0]['answer'] = 'secret'; v[0]['correct'] = False
        np.testing.assert_array_equal(x, features(v, plans))

    def test_dispersion_makes_old_per_request_token_pruning_invalid(self):
        v = values(); v[1]['STOP']['action_tokens'] = 1000.
        m = model('tail'); m['heads']['action_wall_seconds'] = [0.]*len(TAIL_FIELDS)
        m['heads']['action_wall_seconds'][TAIL_FIELDS.index('generated_std_k')] = 10.
        cost = predict(m, v, np.array([[0, 0], [2, 0]], np.int8))
        self.assertLess(cost[1, 0], cost[0, 0])

    def test_exact_small_search_finds_quality_preserving_cheaper_stop(self):
        actions, resource, meta = plan(values(), states(), model(), gpu_rate=.7,
            controller_reserve_seconds=.01)
        self.assertEqual(actions, ['STOP', 'STOP'])
        self.assertTrue(meta['search_exact']); self.assertFalse(meta['fallback'])
        self.assertTrue(meta['predicted_constraints_feasible'])
        self.assertGreater(resource['gpu_usd_per_query'], 0.)
        self.assertFalse(meta['old_dominance_pruning_used'])

    def test_quality_floor_does_not_silently_accept_lower_predicted_quality(self):
        actions, _, meta = plan(values(stop_probability=.7), states(), model(), gpu_rate=.7,
            controller_reserve_seconds=.01)
        self.assertEqual(actions, ['CONTINUE512']*2)
        self.assertTrue(meta['fallback']); self.assertTrue(meta['fallback_may_exceed_requested_caps'])
        self.assertFalse(meta['predicted_constraints_feasible'])

    def test_empirical_resource_buffer_can_reject_an_optimistic_plan(self):
        m = model(); m['difference_error_radius_seconds'] = {'wall': 100., 'latency': 100.}
        actions, _, meta = plan(values(), states(), m, gpu_rate=.7)
        self.assertTrue(meta['fallback']); self.assertEqual(actions, ['CONTINUE512']*2)

    def test_beam_retains_reference_and_uniform_plans_and_respects_eligibility(self):
        allowed = [[0, 1, 2, 3, 5] for _ in range(8)]; refs = [2]*8
        def evaluate(p):
            cost = p.sum(1)+1.; return cost/100, cost/100, np.c_[cost, cost]
        p, exact = candidate_plans(allowed, refs, evaluate, np.ones(2), 64)
        self.assertFalse(exact); self.assertLessEqual(len(p), 64+7)
        for a in allowed[0]: self.assertTrue(((p == a).all(1)).any())
        self.assertFalse((p == 4).any())

    def test_serialized_model_has_identical_predictions_and_rejects_bad_weights(self):
        m = model('tail'); p = np.array([[0, 2]], np.int8)
        np.testing.assert_array_equal(predict(m, values(), p), predict(json.loads(json.dumps(m)), values(), p))
        m['heads']['action_wall_seconds'][1] = -1
        with self.assertRaisesRegex(ValueError, 'weights'): predict(m, values(), p)

    def test_fit_recovers_nonnegative_physical_targets_without_reading_correctness(self):
        rng = np.random.default_rng(4); pred = {str(i): values(1)[0] for i in range(8)}
        batches = []
        for j in range(40):
            acts = [2]*8 if j == 0 else rng.integers(0, 6, 8).tolist()
            v = [pred[str(i)] for i in range(8)]
            x = features(v, np.array([acts]), 'legacy')[0]
            wall = float(x@np.array([1, 2, 3, .2, .3, 1, .1]))
            batches.append({'block_index': 0, 'repeat': 0, 'kind': 'uniform' if j == 0 else 'mixed',
                'target_action_id': 'CONTINUE512' if j == 0 else None, 'action_wall_seconds': wall,
                'queries': [{'state': {'problem_id': str(i)}, 'decision': {'action_id': ACTION_IDS[a]},
                    'latency_seconds': wall*.5} for i, a in enumerate(acts)]})
        m = fit(batches, pred, 'legacy', paired=True, alpha=.001)
        self.assertTrue(np.all(np.array(m['heads']['action_wall_seconds']) >= 0))
        self.assertLess(abs(predict(m, [pred[str(i)] for i in range(8)], np.array([[2]*8]))[0, 0]
            - batches[0]['action_wall_seconds']), .05)
        batches[0]['queries'][0]['state']['problem_id'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'membership'): reference_indices(batches)


if __name__ == '__main__': unittest.main()
