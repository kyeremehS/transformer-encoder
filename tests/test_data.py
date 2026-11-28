import unittest

import torch

try:
    from utils.data import build_vocab, make_collate
    HAS_TORCHTEXT = True
except ModuleNotFoundError as error:
    if error.name != "torchtext":
        raise  # a genuine import error in utils/data.py must not be silently skipped
    HAS_TORCHTEXT = False


@unittest.skipUnless(HAS_TORCHTEXT, "torchtext is not installed")
class DataTest(unittest.TestCase):
    def setUp(self):
        from torchtext.data.utils import get_tokenizer

        self.tokenizer = get_tokenizer("basic_english")
        train_iter = [
            (1, "cat sits"),
            (2, "dog runs fast"),
            (3, "bird"),
            (4, "fish swims"),
        ]
        self.vocab = build_vocab(iter(train_iter), self.tokenizer)
        self.collate = make_collate(self.vocab, self.tokenizer, max_len=6)

    def test_labels_shifted_to_zero_based(self):
        _, labels = self.collate([(1, "cat sits"), (4, "fish swims")])
        self.assertTrue(torch.equal(labels, torch.tensor([0, 3])))

    def test_sequences_padded_to_max_len(self):
        texts, _ = self.collate([(1, "cat")])
        self.assertEqual(texts.shape, (1, 6))
        self.assertEqual(texts[0, 1].item(), self.vocab["<pad>"])

    def test_truncation_to_max_len(self):
        texts, _ = self.collate([(1, "one two three four five six seven")])
        self.assertEqual(texts.shape, (1, 6))

    def test_oov_maps_to_unk(self):
        texts, _ = self.collate([(1, "zzzunknownword")])
        self.assertEqual(texts[0, 0].item(), self.vocab["<unk>"])

    def test_pad_index_is_zero(self):
        self.assertEqual(self.vocab["<pad>"], 0)
        self.assertEqual(self.vocab.get_itos()[0], "<pad>")


if __name__ == "__main__":
    unittest.main()
