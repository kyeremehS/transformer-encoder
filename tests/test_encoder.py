import unittest

import torch

from models.encoder import TransformerClassifier


def tiny_config(use_dyt=False):
    return {
        "d_model": 16,
        "num_heads": 4,
        "d_ff": 32,
        "dropout": 0.0,
        "num_classes": 4,
        "max_len": 8,
        "num_layers": 2,
        "use_dyt": use_dyt,
    }


class TransformerClassifierTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def make_model(self, use_dyt=False):
        model = TransformerClassifier(vocab_size=50, config=tiny_config(use_dyt), pad_idx=0)
        model.eval()
        return model

    def test_output_shape(self):
        model = self.make_model()
        x = torch.tensor([[3, 4, 5, 6, 0, 0]])
        self.assertEqual(model(x).shape, (1, 4))

    def test_pad_embedding_does_not_leak_into_outputs(self):
        # Perturbing the <pad> embedding must not change predictions. This is
        # the end-to-end regression test for the missing padding mask.
        model = self.make_model()
        x = torch.tensor([[3, 4, 5, 6, 0, 0]])
        with torch.no_grad():
            y1 = model(x)
            model.embedding.weight[0].add_(1.0)  # perturb the <pad> embedding
            y2 = model(x)
        self.assertTrue(torch.allclose(y1, y2, atol=1e-5))

    def test_pad_embedding_receives_no_gradient(self):
        model = self.make_model()
        model.train()
        x = torch.tensor([[3, 4, 5, 6, 0, 0]])
        model(x).sum().backward()
        pad_grad = model.embedding.weight.grad[0]
        self.assertTrue(torch.allclose(pad_grad, torch.zeros_like(pad_grad), atol=1e-8))

    def test_real_tokens_do_receive_gradient(self):
        # Sanity check that the zero-gradient test above is not vacuous.
        model = self.make_model()
        model.train()
        x = torch.tensor([[3, 4, 5, 6, 0, 0]])
        model(x).sum().backward()
        real_grad = model.embedding.weight.grad[3]
        self.assertGreater(real_grad.abs().max().item(), 0.0)

    def test_input_is_not_ignored(self):
        model = self.make_model()
        y1 = model(torch.tensor([[3, 4, 5, 0, 0, 0]]))
        y2 = model(torch.tensor([[9, 9, 9, 0, 0, 0]]))
        self.assertFalse(torch.allclose(y1, y2))

    def test_dyt_variant_forward(self):
        model = self.make_model(use_dyt=True)
        x = torch.tensor([[3, 4, 5, 6, 0, 0]])
        self.assertEqual(model(x).shape, (1, 4))

    def test_rejects_wrong_rank(self):
        model = self.make_model()
        with self.assertRaises(ValueError):
            model(torch.randn(2, 3, 16))


if __name__ == "__main__":
    unittest.main()
