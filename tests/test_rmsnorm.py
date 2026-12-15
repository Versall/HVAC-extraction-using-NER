import tempfile
import unittest
from pathlib import Path

import torch
from transformers import BertConfig

from hvac.data import LABELS
from hvac.model import HVACModel, restore


class CharacterNorm(unittest.TestCase):
    def test_cte_norm_and_padding(self):
        cfg = BertConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_hidden_layers=1,
        )
        model = HVACModel(6, cfg)
        norms = [m for m in model.cte.modules() if isinstance(m, torch.nn.RMSNorm)]
        self.assertEqual(len(norms), 4)
        self.assertIsInstance(model.bert.embeddings.LayerNorm, torch.nn.LayerNorm)
        ids = torch.tensor([[2, 3, 4]])
        model.cte(ids).sum().backward()
        for norm in norms:
            self.assertGreater(norm.weight.grad.abs().sum().item(), 0)
        model.eval()
        with torch.inference_mode():
            torch.testing.assert_close(
                model.cte(ids), model.cte(torch.tensor([[2, 3, 4, 0, 0]]))
            )
            old = HVACModel(6, cfg, legacy=True).eval()
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "old.pt"
                torch.save(
                    {
                        "model": old.state_dict(),
                        "labels": LABELS,
                        "config": cfg.to_dict(),
                        "vocab": list(range(6)),
                    },
                    path,
                )
                loaded, _ = restore(path, torch.device("cpu"))
                torch.testing.assert_close(old.cte(ids), loaded.cte(ids))
