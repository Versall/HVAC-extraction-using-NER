import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from hvac.visualize import render


class Charts(unittest.TestCase):
    def test_render(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            history = out / "history.json"
            (out / "metrics.json").write_text('{"partition":"test"}')
            for key in ["token", "entity"]:
                (out / (key + "_confusion.csv")).write_text(
                    "actual,A,B\nA,1,2\nB,0,0\n"
                )
            render(out, history)
            self.assertEqual(len(list(out.glob("*.png"))), 2)
            history.write_text(
                json.dumps(
                    [
                        {
                            "epoch": i,
                            "loss": 1 / i,
                            "validation": {"entity": {"micro": {"f1": i / 5}}},
                        }
                        for i in range(1, 6)
                    ]
                )
            )
            render(out, history)
            for name in [
                "entity_confusion",
                "token_confusion",
                "training_loss",
                "validation_f1",
            ]:
                with Image.open(out / (name + ".png")) as image:
                    self.assertEqual(image.format, "PNG")
                    image.verify()
