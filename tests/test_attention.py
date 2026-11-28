import unittest

import torch

from models.attention import MultiheadAttention


class MultiheadAttentionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.mha = MultiheadAttention(d_model=16, num_heads=4, dropout=0.0)
        self.mha.eval()

    def test_output_shapes(self):
        x = torch.randn(2, 5, 16)
        output, weights = self.mha(x)
        self.assertEqual(output.shape, (2, 5, 16))
        self.assertEqual(weights.shape, (2, 4, 5, 5))

    def test_padding_invariance(self):
        # Outputs at real (non-padded) positions must not depend on the values
        # at masked positions. This fails whenever the mask is dropped or
        # applied incorrectly.
        real = torch.randn(2, 3, 16)
        pad = torch.randn(2, 2, 16)
        x = torch.cat([real, pad], dim=1)
        mask = torch.ones(2, 1, 1, 5, dtype=torch.bool)
        mask[..., 3:] = False  # last two positions are padding

        out1, _ = self.mha(x, mask=mask)

        x2 = x.clone()
        x2[:, 3:, :] = torch.randn(2, 2, 16)  # perturb pad representations
        out2, _ = self.mha(x2, mask=mask)

        self.assertTrue(torch.allclose(out1[:, :3], out2[:, :3], atol=1e-6))

    def test_matches_torch_multihead_attention(self):
        # With identical weights, the implementation must agree numerically
        # with torch.nn.MultiheadAttention.
        ref = torch.nn.MultiheadAttention(16, 4, dropout=0.0, batch_first=True)
        ref.eval()
        with torch.no_grad():
            ref.in_proj_weight.copy_(
                torch.cat([self.mha.W_Q.weight, self.mha.W_K.weight, self.mha.W_V.weight], dim=0)
            )
            ref.in_proj_bias.copy_(
                torch.cat([self.mha.W_Q.bias, self.mha.W_K.bias, self.mha.W_V.bias], dim=0)
            )
            ref.out_proj.weight.copy_(self.mha.W_0.weight)
            ref.out_proj.bias.copy_(self.mha.W_0.bias)

        x = torch.randn(2, 5, 16)
        out_ours, _ = self.mha(x)
        out_ref, _ = ref(x, x, x)
        self.assertTrue(torch.allclose(out_ours, out_ref, atol=1e-5))

    def test_masked_key_weights_near_zero(self):
        # Softmax weights over masked keys must collapse to ~0.
        x = torch.randn(1, 4, 16)
        mask = torch.ones(1, 1, 1, 4, dtype=torch.bool)
        mask[..., 2:] = False
        _, weights = self.mha(x, mask=mask)
        self.assertTrue(torch.all(weights[..., 2:] < 1e-8))


if __name__ == "__main__":
    unittest.main()
