import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import BertConfig

from hvac.evaluate import run
from hvac.model import HVACModel
from hvac.train import atomic, train


class Resume(unittest.TestCase):
    def test_transfer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            split = root / "split.json"
            split.write_text(
                json.dumps(
                    {"train": ["a", "unused"], "validation": ["b"], "test": ["c"]}
                )
            )
            with (root / "sample.jsonl").open("w") as stream:
                for source in "aaaaaaabc":
                    print(
                        json.dumps(
                            {
                                "source_file": source,
                                "tokens": ["Fan"],
                                "text": "Fan",
                                "labels": ["B-COMPONENT"],
                                "reviewed": True,
                            }
                        ),
                        file=stream,
                    )
            a = SimpleNamespace(
                input=root,
                out=root / "full",
                batch=2,
                accumulate=2,
                threads=1,
                epochs=2,
                save_every=1,
                patience=5,
                head_lr=1e-4,
                bert_lr=2e-5,
                split=split,
                documents=["a"],
                cpu=True,
                check=False,
                resume=False,
            )
            cfg = BertConfig(
                vocab_size=128,
                hidden_size=32,
                intermediate_size=64,
                num_attention_heads=4,
                num_hidden_layers=1,
            )

            def small(size, config=None):
                return HVACModel(size, config or cfg)

            def interrupt(path, obj):
                atomic(path, obj)
                if path.name == "last.pt":
                    raise InterruptedError()

            def read():
                return torch.load(
                    a.out / "last.pt", map_location="cpu", weights_only=True
                )

            with patch("hvac.train.HVACModel", small):
                train(a)
                full = read()
                a.out = root / "paused"
                with (
                    patch("hvac.train.atomic", interrupt),
                    self.assertRaises(InterruptedError),
                ):
                    train(a)
                self.assertEqual(read()["offset"], 4)
                a.out = a.out.rename(root / "transferred")
                a.resume = True
                train(a)
                resumed = read()
                self.assertEqual(full["step"], resumed["step"])
                for key, tensor in full["model"].items():
                    self.assertTrue(torch.equal(tensor, resumed["model"][key]), key)
                a.epochs, a.batch, a.accumulate = 3, 1, 4
                train(a)
                self.assertEqual(read()["epoch"], 3)
                self.assertTrue((a.out / "test.json").is_file())
                result = run(SimpleNamespace(
                    checkpoint=a.out / "best.pt", input=root, split=None,
                    partition="all", batch=2, cpu=True, out=None,
                ))
                self.assertEqual(list(result), ["train", "validation", "test", "overall"])
                self.assertEqual(result["overall"]["windows"], 9)
                self.assertEqual(result["overall"]["entity"]["micro"]["support"], 9)
                folder = a.out / "evaluation" / "best-all"
                self.assertEqual(len((folder / "comparison.csv").read_bytes().splitlines()), 5)
                for part in result:
                    self.assertTrue((folder / part / "entity_confusion.csv").is_file())
                a.documents = ["b"]
                with self.assertRaises(ValueError):
                    train(a)
                a.documents = ["a"]
                with (root / "sample.jsonl").open("a") as stream:
                    print(
                        json.dumps(
                            {
                                "source_file": "a",
                                "tokens": ["Motor"],
                                "text": "Motor",
                                "labels": ["B-COMPONENT"],
                                "reviewed": True,
                            }
                        ),
                        file=stream,
                    )
                with self.assertRaisesRegex(ValueError, "Dataset or split changed"):
                    train(a)
