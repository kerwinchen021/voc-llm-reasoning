import unittest
import numpy as np
import torch

from scripts.stop_gain_budget import guard
from scripts.stop_gain_lora import folds, utility_loss


class StopGainTrainingTests(unittest.TestCase):
    def test_question_holdouts_exclude_every_fit_and_cover_new_bank_once(self):
        held = []
        for fold in folds():
            self.assertEqual(len(fold['fit']), 832)
            self.assertFalse(set(fold['fit']) & set(fold['held']))
            self.assertTrue(set(range(640)).issubset(fold['fit']))
            held += fold['held']
        self.assertEqual(sorted(held), list(range(640, 896)))

    def test_masked_unavailable_outcomes_cannot_change_gradient(self):
        torch.manual_seed(8)
        raw = torch.randn(3, 6, 3, requires_grad=True)
        target = torch.rand(3, 6, 3); mask = torch.ones(3, 6, dtype=torch.bool); mask[:, 4] = False
        first, _ = utility_loss(raw, target, mask, .1)
        gradient = torch.autograd.grad(first, raw)[0]
        changed = target.clone(); changed[:, 4] = torch.tensor([.95, 12., 17.])
        second, _ = utility_loss(raw, changed, mask, .1)
        other = torch.autograd.grad(second, raw)[0]
        self.assertTrue(torch.equal(first, second) and torch.equal(gradient, other))

    def test_gradient_improves_known_stop_relative_action(self):
        raw = torch.zeros(4, 6, 3, requires_grad=True)
        target = torch.ones(4, 6, 3); target[:, 0, 0] = 0.
        mask = torch.ones(4, 6, dtype=torch.bool)
        initial, _ = utility_loss(raw, target, mask, .05)
        gradient = torch.autograd.grad(initial, raw)[0]
        updated, parts = utility_loss(raw-.1*gradient, target, mask, .05)
        self.assertLess(float(updated.detach()), float(initial.detach()))
        self.assertTrue(all(np.isfinite(v) for v in parts.values()))

    def test_guards_never_reset_ledger_or_spend_shutdown_reserve(self):
        for hourly in (1., 1.1):
            for failure in (0., .02):
                plan = guard(68.91083595468298, hourly, failure)
                self.assertLessEqual(plan['worst_cumulative_planning_usd'], 70.)
                self.assertGreaterEqual(plan['provider_seconds_limit']-plan['guest_seconds_limit'], 440)
                self.assertFalse(plan['allowance_reset'])
        for args in ((69.9, 1.1), (68.91083595468298, 1.3), (68.91083595468298, 1.1, .5)):
            with self.assertRaises(ValueError): guard(*args)


if __name__ == '__main__': unittest.main()
