"""Token offsets, contextual BIO annotations and document-level partitioning."""

import json
import re
import string
from pathlib import Path

CATEGORIES = [
    "COMPONENT",
    "REFRIGERANT",
    "PRESSURE_UNIT",
    "TEMPERATURE_UNIT",
    "POWER_UNIT",
    "ENERGY_UNIT",
    "CAPACITY_UNIT",
]
LABELS = ["O"] + [f"{prefix}-{cat}" for cat in CATEGORIES for prefix in "BI"]
TOKEN = re.compile(
    r"°[CF]|[\wµμΩ℃℉]+(?:[./‐‑–-](?=\w)\w+)*(?:°[CF]|[℃℉%])?|[^\s]", re.IGNORECASE
)


def tokenize(text):
    return [m.group() for m in TOKEN.finditer(text)]


def entities(tags):
    start = cat = None
    for i, tag in enumerate([*tags, "O"]):
        if cat and tag != "I-" + cat:
            yield start, i, cat
            cat = None
        if tag != "O" and cat is None:
            start, cat = i, tag[2:]


def records(folder):
    for path in sorted(Path(folder).glob("*.jsonl")):
        with path.open(encoding="utf8") as stream:
            for line in stream:
                yield json.loads(line)


def dataset(folder, split, selected=None):
    groups = (
        dict(split)
        if isinstance(split, dict)
        else json.loads(Path(split).read_text(encoding="utf-8-sig"))
    )
    names = [name for key in ("train", "validation", "test") for name in groups[key]]
    if len(names) != len(set(names)):
        raise ValueError("Document overlap in split")
    lookup = {name: k for k in groups for name in groups[k]}
    if selected is not None:
        if (
            not selected
            or len(set(selected)) != len(selected)
            or not set(selected) <= set(groups["train"])
        ):
            raise ValueError("Select distinct training documents from the split")
        groups["train"] = selected
        names = [n for group in groups.values() for n in group]
    partitions = {k: [] for k in groups}
    chars = set(
        string.ascii_letters + string.digits + string.punctuation + "°℃℉µμΩΔ±×÷²³≤≥–−"
    )
    seen = set()
    for row in records(folder):
        if (
            row["reviewed"] is not True
            or row.get("annotation_source") != "codex_context"
        ):
            continue
        name = row["source_file"]
        if name not in names:
            if selected is not None:
                continue
            raise ValueError(f"Unexpected document: {name}")
        group = lookup[name]
        seen.add(name)
        tokens, tags = row["tokens"], row["labels"]
        if not tokens or tokens != tokenize(row["text"]) or len(tokens) != len(tags):
            raise ValueError(row["sentence_id"])
        for i, t in enumerate(tags):
            if t.startswith("I-") and (not i or tags[i - 1][2:] != t[2:]):
                raise ValueError(row["sentence_id"])
        if group == "train":
            chars.update("".join(tokens))
        ids = [LABELS.index(t) for t in tags]
        for i in range(0, len(ids), 510):
            partitions[group].append((tokens[i : i + 510], ids[i : i + 510]))
    if set(names) != seen or not all(partitions.values()):
        raise ValueError(
            f"Missing eligible documents: {set(names) - seen}. Verify annotation_source and split."
        )
    vocab = {v: k for k, v in enumerate(["[PAD]", "[UNK]", "[REP]", *sorted(chars)])}
    return partitions, vocab
