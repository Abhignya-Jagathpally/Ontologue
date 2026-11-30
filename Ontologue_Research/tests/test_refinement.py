import unittest

import torch
from refinement import HierarchyRefinement, masked_branch_loss


class RefinementTests(unittest.TestCase):
    def setUp(self):
        # A small diamond DAG: 0 -> 1,2 -> 3; node 4 is independent.
        self.model = HierarchyRefinement([(), (0,), (0,), (1, 2), ()], 2).double()
        self.b = torch.tensor([[.9, .7, .6, .4, .1], [.8, .5, .5, .3, .0]], dtype=torch.float64)
        self.x = torch.tensor([[[1., 0.], [0., 1.], [1., 1.], [-1., 0.], [0., 0.]]]*2, dtype=torch.float64)
        self.r = torch.ones_like(self.b)

    def test_zero_initialization(self):
        p, _, d = self.model(self.b, self.x, self.r)
        torch.testing.assert_close(p, self.b)
        self.assertTrue((d == 0).all())

    def test_no_evidence(self):
        with torch.no_grad():
            self.model.evidence.weight.fill_(2.)
        p, _, _ = self.model(self.b, self.x, self.r * 0)
        torch.testing.assert_close(p, self.b)

    def test_hierarchy_and_bound(self):
        with torch.no_grad():
            self.model.evidence.weight.fill_(9.)
        p, q, d = self.model(self.b, self.x, self.r)
        self.assertTrue((p >= 0).all() and (p <= 1).all())
        self.assertTrue((q >= 0).all() and (q <= 1).all())
        self.assertTrue((d.abs() <= self.model.max_log_odds).all())
        for i, ps in enumerate(self.model.parents):
            for j in ps:
                self.assertTrue((p[:, i] <= p[:, j]).all())

    def test_unsupported_zero(self):
        with torch.no_grad():
            self.model.evidence.weight.fill_(2.)
        p, _, _ = self.model(self.b, self.x, self.r)
        self.assertEqual(p[1, 4].item(), 0.)

    def test_mask_and_gradient(self):
        _, q, _ = self.model(self.b, self.x, self.r)
        observed = torch.zeros_like(self.b, dtype=torch.bool)
        observed[:, 3] = True
        y = torch.full_like(self.b, float('nan'))
        y[:, 3] = 0
        loss = masked_branch_loss(q, y, observed)
        loss.backward()
        self.assertTrue(torch.isfinite(self.model.evidence.weight.grad).all())
        self.assertGreater(self.model.evidence.weight.grad.abs().sum().item(), 0.)
        y[~observed] = 1
        torch.testing.assert_close(loss, masked_branch_loss(q, y, observed))

    def test_invalid_hierarchy(self):
        b = self.b.clone()
        b[:, 3] = .95
        with self.assertRaises(ValueError):
            self.model(b, self.x, self.r)

    def test_empty_mask(self):
        with self.assertRaises(ValueError):
            masked_branch_loss(self.b, self.b, torch.zeros_like(self.b, dtype=torch.bool))

    def test_training_step(self):
        observed = torch.zeros_like(self.b, dtype=torch.bool)
        observed[:, 3] = True
        y = torch.zeros_like(self.b)
        optimizer = torch.optim.SGD(self.model.parameters(), lr=.2)
        def objective():
            _, q, _ = self.model(self.b, self.x, self.r)
            return masked_branch_loss(q, y, observed)
        start = objective().item()
        for _ in range(20):
            optimizer.zero_grad(); loss = objective(); loss.backward(); optimizer.step()
        self.assertLess(objective().item(), start)
        print(f'Fixture masked BCE: {start:.6f} -> {objective().item():.6f}')


if __name__ == '__main__':
    unittest.main()
