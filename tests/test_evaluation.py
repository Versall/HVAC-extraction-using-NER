import unittest

import torch

from hvac.evaluate import measure
from hvac.train import evaluate


class Metrics(unittest.TestCase):
    def test_exact_match(self):
        y = torch.tensor([[1, 2, 0, 3, -100], [1, 0, 0, 0, 0]])
        pred = torch.tensor([[1, 0, 0, 3, 1], [3, 0, 0, 0, 0]])
        logits = torch.nn.functional.one_hot(pred, 15).float()
        device = torch.device("cpu")
        model = torch.nn.Identity()
        loader = [(logits, y)]
        old = evaluate(model, loader, device)
        new, t, e = measure(model, loader, device, torch.ones(15))
        for level in ("token", "entity"):
            for label, value in old[level].items():
                self.assertEqual(value, new[level][label])
        self.assertEqual(old["accuracy"], new["accuracy"])
        self.assertEqual(int(t.sum()), 9)
        self.assertEqual(int(e[-1, 0]), 1)
        self.assertEqual(int(e[0, -1]), 1)
        self.assertEqual(int(e[0, 1]), 1)
        self.assertAlmostEqual(new["entity"]["macro"]["f1"], 2 / 21)
        self.assertAlmostEqual(new["entity"]["weighted"]["f1"], 2 / 9)
