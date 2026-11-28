import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader, TensorDataset

from train.trainer import train, evaluate


class FixedModel(nn.Module):
    """Returns its input as logits, so expected losses can be computed exactly."""

    def forward(self, x):
        return x


class EvaluateTest(unittest.TestCase):
    def test_per_sample_accuracy_and_loss(self):
        # Batch 1 (size 2): both correct. Batch 2 (size 1): wrong.
        # With per-sample averaging the last small batch must not dominate
        # the reported loss.
        logits = torch.tensor([[10.0, 0.0], [0.0, 10.0], [8.0, 0.0]])
        labels = torch.tensor([0, 1, 1])
        loader = DataLoader(TensorDataset(logits, labels), batch_size=2)

        loss, acc = evaluate(FixedModel(), loader, nn.CrossEntropyLoss(), torch.device("cpu"))

        self.assertAlmostEqual(acc, 2 / 3, places=6)
        expected_loss = F.cross_entropy(logits, labels).item()
        self.assertAlmostEqual(loss, expected_loss, places=5)

    def test_accuracy_over_multiple_batches(self):
        logits = torch.tensor([[5.0, 0.0], [0.0, 5.0], [5.0, 0.0], [5.0, 0.0]])
        labels = torch.tensor([0, 0, 1, 0])
        loader = DataLoader(TensorDataset(logits, labels), batch_size=2)

        _, acc = evaluate(FixedModel(), loader, nn.CrossEntropyLoss(), torch.device("cpu"))
        self.assertAlmostEqual(acc, 0.5, places=6)


class TrainTest(unittest.TestCase):
    def test_train_updates_model(self):
        torch.manual_seed(0)
        model = nn.Linear(4, 2)
        weights_before = model.weight.detach().clone()
        data = TensorDataset(torch.randn(8, 4), torch.randint(0, 2, (8,)))
        loader = DataLoader(data, batch_size=4)

        loss, acc = train(
            model,
            loader,
            optim.SGD(model.parameters(), lr=0.1),
            nn.CrossEntropyLoss(),
            torch.device("cpu"),
        )

        self.assertFalse(torch.equal(weights_before, model.weight.detach()))
        self.assertTrue(0.0 <= acc <= 1.0)
        self.assertGreater(loss, 0.0)


if __name__ == "__main__":
    unittest.main()
