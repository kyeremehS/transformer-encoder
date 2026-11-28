import unittest

import torch
from torch.utils.data import random_split

from models.encoder import TransformerClassifier


def tiny_config(use_dyt):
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


class ReproducibilityTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_random_split_is_seed_deterministic(self):
        # build_dataset seeds the split (and shuffle) generators with `seed`
        # alone; the norm type is not an input, so LayerNorm and DyT runs at
        # the same seed see identical train/val subsets, vocab and batch order.
        data = list(range(1000))
        generator_a = torch.Generator().manual_seed(7)
        generator_b = torch.Generator().manual_seed(7)
        train_a, val_a = random_split(data, [800, 200], generator=generator_a)
        train_b, val_b = random_split(data, [800, 200], generator=generator_b)
        self.assertEqual(train_a.indices, train_b.indices)
        self.assertEqual(val_a.indices, val_b.indices)

    def test_shared_weights_initialize_identically_across_norm_variants(self):
        torch.manual_seed(11)
        ln_model = TransformerClassifier(vocab_size=50, config=tiny_config(use_dyt=False), pad_idx=0)
        torch.manual_seed(11)
        dyt_model = TransformerClassifier(vocab_size=50, config=tiny_config(use_dyt=True), pad_idx=0)

        ln_params = dict(ln_model.named_parameters())
        dyt_params = dict(dyt_model.named_parameters())

        # DyT may only add alpha scalars relative to LayerNorm
        extra = set(dyt_params) - set(ln_params)
        self.assertTrue(extra)
        self.assertEqual({name for name in extra if "alpha" in name}, extra)

        # Every shared parameter (embedding, attention, FFN, classifier) must
        # receive the same initialization under the same seed
        shared = [name for name in ln_params if ".norm." not in name]
        self.assertTrue(shared)
        for name in shared:
            self.assertTrue(torch.equal(ln_params[name], dyt_params[name]), name)

    def test_different_seeds_initialize_differently(self):
        # Sanity check that the parity test above is not vacuous
        torch.manual_seed(11)
        model_a = TransformerClassifier(vocab_size=50, config=tiny_config(use_dyt=False), pad_idx=0)
        torch.manual_seed(12)
        model_b = TransformerClassifier(vocab_size=50, config=tiny_config(use_dyt=False), pad_idx=0)
        self.assertFalse(
            torch.equal(model_a.embedding.weight, model_b.embedding.weight)
        )


if __name__ == "__main__":
    unittest.main()
