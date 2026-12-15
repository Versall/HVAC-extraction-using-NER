import csv
import json
import re
from collections import Counter
from itertools import islice

import pymupdf as pdf
import torch

from .data import CATEGORIES, LABELS, TOKEN, entities
from .extract import extract
from .model import collate, precision, restore

COLORS = [
    (1, 0.85, 0),
    (0.2, 0.9, 0.5),
    (0.2, 0.7, 1),
    (1, 0.35, 0.3),
    (0.95, 0.4, 0.85),
    (0.6, 0.4, 1),
    (1, 0.6, 0.2),
]


def batches(stream, size):
    stream = iter(stream)
    while batch := list(islice(stream, size)):
        yield batch


@torch.inference_mode()
def predict(stream, model, vocab, device, size):
    for rows in batches(stream, size):
        matches = [list(TOKEN.finditer(row["text"])) for row in rows]
        sequences = [[m.group() for m in ms] for ms in matches]
        predictions = [[] for _ in rows]
        for offset in range(0, max(map(len, sequences)), 510):
            ids = [i for i, s in enumerate(sequences) if len(s) > offset]
            parts = [sequences[i][offset : offset + 510] for i in ids]
            x, _ = collate([(s, [0] * len(s)) for s in parts], vocab)
            with precision(device):
                logits = model(x.to(device))
            conf, labels = logits.float().softmax(-1).max(-1)
            for i, s, y, p in zip(ids, parts, labels.tolist(), conf.tolist()):
                predictions[i].extend(zip(y[: len(s)], p[: len(s)]))
        for row, ms, pairs in zip(rows, matches, predictions):
            words = list(re.finditer(r"\S+", row["text"]))
            for a, b, cat in entities([LABELS[y] for y, _ in pairs]):
                start, end = ms[a].start(), ms[b - 1].end()
                boxes = [
                    box
                    for word, box in zip(words, row["boxes"])
                    if word.start() < end and word.end() > start
                ]
                yield {
                    k: row[k] for k in ["document", "page", "section", "sentence_id"]
                } | dict(
                    entity=row["text"][start:end],
                    category=cat,
                    start=start,
                    end=end,
                    confidence=sum(p for _, p in pairs[a:b]) / (b - a),
                    boxes=boxes,
                )


def export(source, out, items):
    counts = Counter()
    with (
        pdf.open(source) as doc,
        (out / "entities.csv").open("w", encoding="utf-8-sig", newline="") as f,
    ):
        writer = csv.DictWriter(
            f,
            [
                "document",
                "page",
                "section",
                "sentence_id",
                "entity",
                "category",
                "start",
                "end",
                "confidence",
                "boxes",
            ],
        )
        writer.writeheader()
        for item in items:
            cat = item["category"]
            counts[cat] += 1
            writer.writerow(item)
            page = doc[item["page"] - 1]
            boxes = [
                pdf.Rect(box) for box in item["boxes"] if not pdf.Rect(box).is_empty
            ]
            if boxes:
                mark = page.add_highlight_annot([box.quad for box in boxes])
                mark.set_colors(stroke=COLORS[CATEGORIES.index(cat)])
                mark.set_info(content=cat + " " + item["entity"])
                mark.update()
        doc.save(out / "highlighted.pdf")
    (out / "summary.json").write_text(
        json.dumps({k: counts[k] for k in CATEGORIES}, indent=2)
    )


def infer(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab = restore(args.checkpoint, device)
    args.out.mkdir(parents=True, exist_ok=False)
    extract(args.input, args.out, args.mode)
    with (args.out / (args.input.name + ".jsonl")).open(encoding="utf8") as stream:
        export(
            args.input,
            args.out,
            predict(map(json.loads, stream), model, vocab, device, args.batch),
        )
