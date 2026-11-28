import unittest

import torch

from utils.DyT import DyT


class DyTTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_matches_reference_formula(self):
        dyt = DyT(8)
        x = torch.randn(4, 8)
        expected = torch.tanh(dyt.alpha * x) * dyt.weight + dyt.bias
        self.assertTrue(torch.allclose(dyt(x), expected))

    def test_output_shape_preserved(self):
        dyt = DyT(8)
        x = torch.randn(2, 5, 8)
        self.assertEqual(dyt(x).shape, x.shape)

    def test_parameters_are_learnable(self):
        dyt = DyT(8)
        names = [name for name, _ in dyt.named_parameters()]
        self.assertEqual(sorted(names), ["alpha", "bias", "weight"])

    def test_gradients_flow(self):
        dyt = DyT(8)
        x = torch.randn(4, 8)
        dyt(x).sum().backward()
        self.assertIsNotNone(dyt.alpha.grad)
        self.assertIsNotNone(dyt.weight.grad)
        self.assertIsNotNone(dyt.bias.grad)

    def test_alpha_init_value(self):
        self.assertAlmostEqual(DyT(8).alpha.item(), 0.5)
        self.assertAlmostEqual(DyT(8, alpha_init_value=1.0).alpha.item(), 1.0)


if __name__ == "__main__":
    unittest.main()
