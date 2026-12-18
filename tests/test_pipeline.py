import json
import tempfile
import unittest
from pathlib import Path

import pymupdf as pdf
import torch
from transformers import BertConfig

from hvac.data import LABELS, dataset, entities, records, tokenize
from hvac.extract import extract
from hvac.model import HVACModel, collate, restore
from hvac.predict import export, predict
from hvac.train import evaluate

torch.set_num_threads(2)


class Pipeline(unittest.TestCase):
    def test_labels(self):
        x = tokenize("Expansion valve R-410A 10MPa 28°C 10kW 2kWh BTU/h.")
        self.assertEqual(x[2:5], ["R-410A", "10MPa", "28°C"])
        self.assertEqual(
            list(entities(["I-COMPONENT", "I-COMPONENT"])), [(0, 2, "COMPONENT")]
        )

    def test_split(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "split.json"
            path.write_text(json.dumps(dict(train=["a"], validation=["b"], test=["c"])))
            with (root / "sample.jsonl").open("w", encoding="utf8") as f:
                for name, word in zip("abc", "a猫水"):
                    print(
                        json.dumps(
                            dict(
                                source_file=name,
                                tokens=[word],
                                text=word,
                                labels=["O"],
                                reviewed=True,
                            )
                        ),
                        file=f,
                    )
            _, vocab = dataset(root, path)
            self.assertNotIn("猫", vocab)
            path.write_text(json.dumps(dict(train=["a"], validation=["a"], test=["c"])))
            with self.assertRaises(ValueError):
                dataset(root, path)

    def test_roundtrip(self):
        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            src = root / "manual.pdf"
            with pdf.open() as doc:
                doc.new_page().insert_text((50, 50), "Fan motor. R32")
                doc.save(src)
            extract(src, root)
            rows = list(records(root))
            self.assertEqual([r["text"] for r in rows], ["Fan motor.", "R32"])
            vocab = {"[PAD]": 0, "[UNK]": 1, "[REP]": 2, "R": 3}
            cfg = BertConfig(
                vocab_size=128,
                hidden_size=32,
                intermediate_size=64,
                num_attention_heads=4,
                num_hidden_layers=1,
            )
            model = HVACModel(len(vocab), cfg)
            x, y = collate([(["Fan", "motor"], [1, 2]), (["R32"], [3])], vocab)
            loss = torch.nn.functional.cross_entropy(model(x).transpose(1, 2), y)
            loss.backward()
            self.assertGreater(model.cte.emb.weight.grad.abs().sum().item(), 0)
            self.assertEqual(y[1, 1].item(), -100)
            with torch.no_grad():
                model.head.weight.zero_()
                model.head.bias.zero_()
                model.head.bias[1] = 3
            ckpt = root / "model.pt"
            torch.save(
                dict(
                    config=cfg.to_dict(),
                    labels=LABELS,
                    vocab=vocab,
                    model=model.state_dict(),
                ),
                ckpt,
            )
            device = torch.device("cpu")
            model, vocab = restore(ckpt, device)
            metrics = evaluate(model, [(x, y)], device)
            self.assertEqual(metrics["entity"]["micro"]["support"], 2)
            export(src, root, predict(rows, model, vocab, device, 2))
            with pdf.open(root / "highlighted.pdf") as doc:
                self.assertEqual(len(list(doc[0].annots())), 4)

            from unittest.mock import patch
            from hvac.__main__ import main

            (root / "sessions.json").write_text(
                json.dumps([{"split": {"test": ["sample.pdf"]}}])
            )
            out = root / "test_out"
            with (root / "sample.pdf.jsonl").open("w") as f:
                for word in ["Fan", "R32", "skip"]:
                    print(json.dumps(dict(
                        rows[0], text=word, tokens=[word], labels=["O"],
                        reviewed=word != "skip",
                    )), file=f)
            with patch("sys.argv", [
                "hvac", "predict", "--test", "--checkpoint", str(ckpt),
                "--data", str(root), "--out", str(out),
            ]):
                main()
            results = (out / "predictions.jsonl").read_text().splitlines()
            self.assertEqual(
                [[x["entity"] for x in json.loads(line)["predictions"]] for line in results],
                [["Fan"], ["R32"]],
            )
            html = (out / "samples.html").read_text(encoding="utf8")
            self.assertIn("Fan", html)
            self.assertIn("R32", html)
            self.assertIn("Prediksi tambahan", html)
            self.assertNotIn("skip", html)
