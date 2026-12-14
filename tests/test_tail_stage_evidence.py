import unittest
from scripts.import_tail_stage import accepted
from scripts.analyze_tail_stage import analysis_configurations
from scripts.analyze_joint_v2 import groups, objective_groups


class TailStageEvidenceTests(unittest.TestCase):
    def test_fresh_outcomes_stay_opaque_until_the_choice_seal(self):
        for name in ('smoke32/Fixed_512_batch_8/batches.jsonl', 'smoke32.log'):
            self.assertFalse(accepted(name, 'choices')); self.assertTrue(accepted(name, 'full'))
        for name in ('model/controller.json', 'model/adapter_and_head.safetensors',
            'training/resource-batches.jsonl', 'smoke32/Fixed_512_batch_8/states.jsonl'):
            self.assertTrue(accepted(name, 'choices'))

    def test_pilot_family_comparison_keeps_all_six_controls_and_four_candidates(self):
        cells = analysis_configurations(); points = [{'configuration_id': c['configuration_id']} for c in cells]
        g = groups(points, analysis_configurations); ours, controls = objective_groups(points, analysis_configurations)
        self.assertEqual(len(g['Tail VoC pilot']), 4); self.assertEqual(len(g['All baselines']), 6)
        self.assertEqual(len(g['Fixed budgets']), 4); self.assertEqual(len(g['Fixed verify/restart']), 1)
        self.assertEqual((len(ours), len(controls)), (4, 6))


if __name__ == '__main__': unittest.main()
