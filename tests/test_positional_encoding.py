import unittest

import torch

from utils.postional_encoding import PositionalEncoding


class PositionalEncodingTest(unittest.TestCase):
    def test_forward_adds_pe(self):
        pe = PositionalEncoding(d_model=8, max_len=16)
        x = torch.zeros(2, 5, 8)
        out = pe(x)
        self.assertTrue(torch.allclose(out, pe.pe[:, :5, :].expand(2, -1, -1)))

    def test_first_position_pattern(self):
        # sin(0) = 0 and cos(0) = 1, so row 0 is [0, 1, 0, 1, ...]
        pe = PositionalEncoding(d_model=8, max_len=16)
        expected = torch.zeros(8)
        expected[1::2] = 1.0
        self.assertTrue(torch.allclose(pe.pe[0, 0], expected))

    def test_buffer_is_not_trainable(self):
        pe = PositionalEncoding(d_model=8, max_len=16)
        self.assertEqual(len(list(pe.parameters())), 0)
        self.assertNotIn("pe", dict(pe.named_parameters()))

    def test_output_shape_preserved(self):
        pe = PositionalEncoding(d_model=8, max_len=16)
        x = torch.randn(3, 7, 8)
        self.assertEqual(pe(x).shape, x.shape)

    def test_odd_d_model_raises(self):
        with self.assertRaises(ValueError):
            PositionalEncoding(d_model=7, max_len=16)


if __name__ == "__main__":
    unittest.main()
