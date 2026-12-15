"""Check all annotations and print per-document counts without loading torch."""

import csv
import json
from collections import Counter
from pathlib import Path

from hvac.data import CATEGORIES, dataset, entities, records


def main():
    folder = Path("data/contextual")
    split = Path("split.json")
    groups = json.loads(split.read_text(encoding="utf-8-sig"))
    data, vocab = dataset(folder, split)
    print(
        "Windows:",
        {k: len(rows) for k, rows in data.items()},
        "Vocabulary:",
        len(vocab),
    )
    del data
    counts = {name: Counter() for names in groups.values() for name in names}
    seen = set()
    for row in records(folder):
        sid = row["sentence_id"]
        if sid in seen:
            raise ValueError("Duplicate: " + sid)
        seen.add(sid)
        c = counts[row["source_file"]]
        c["sentences"] += 1
        c["tokens"] += len(row["tokens"])
        c["reviewed"] += row["reviewed"]
        c["positive"] += int(any(t != "O" for t in row["labels"]))
        c.update(cat for _, _, cat in entities(row["labels"]))
    with open("label_counts.csv", "w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(
            f,
            [
                "split",
                "file",
                "sentences",
                "tokens",
                "reviewed",
                "positive",
                *CATEGORIES,
            ],
            restval=0,
        )
        writer.writeheader()
        for k, names in groups.items():
            total = Counter()
            for name in names:
                writer.writerow(dict(split=k, file=name, **counts[name]))
                total.update(counts[name])
            print(k, dict(total))
            if any(not total[cat] for cat in CATEGORIES):
                raise ValueError("Missing category in " + k)
    print("Total", dict(sum(counts.values(), Counter())))


if __name__ == "__main__":
    main()
