import json
import unittest
from pathlib import Path


class TrainingSplit(unittest.TestCase):
    def test_default_documents(self):
        root = Path(__file__).resolve().parents[1]
        split = json.loads((root / "split.json").read_text(encoding="utf8"))
        self.assertEqual({k: len(v) for k, v in split.items()},
                         {"train": 9, "validation": 1, "test": 1})
        names = [name for group in split.values() for name in group]
        self.assertEqual(len(set(names)), 11)
        files = (root / "data/contextual").glob("*.pdf.jsonl")
        self.assertEqual(set(names), {p.stem for p in files})
