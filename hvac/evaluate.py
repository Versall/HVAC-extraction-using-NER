"""Standalone checkpoint evaluation. No training or model downloads."""

import argparse
import csv
import json
import time
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import CATEGORIES, LABELS, dataset, entities
from .model import collate, precision, restore_state
from .train import fingerprint, scores


def summarize(matrix, names):
    counts = {}
    for i, name in enumerate(names):
        tp = int(matrix[i, i])
        counts[name] = (tp, int(matrix[:, i].sum()) - tp, int(matrix[i].sum()) - tp)
    report = scores(counts, names)
    for key, weights in [
        ("macro", [1] * len(names)),
        ("weighted", [report[n]["support"] for n in names]),
    ]:
        report[key] = {
            metric: sum(w * report[n][metric] for n, w in zip(names, weights))
            / max(1, sum(weights))
            for metric in ("precision", "recall", "f1")
        }
        report[key]["support"] = report["micro"]["support"]
    return report


@torch.inference_mode()
def collect(model, loader, device, weights):
    model.eval()
    token = torch.zeros(len(LABELS), len(LABELS), dtype=torch.long)
    span = torch.zeros(len(CATEGORIES) + 1, len(CATEGORIES) + 1, dtype=torch.long)
    indexes = {c: i for i, c in enumerate(CATEGORIES)}
    missing = len(indexes)
    numerator = denominator = 0.0
    for x, y in loader:
        with precision(device):
            logits = model(x.to(device))
        logits = logits.float().cpu()
        valid = y.ne(-100)
        numerator += torch.nn.functional.cross_entropy(
            logits[valid], y[valid], weight=weights, reduction="sum"
        ).item()
        denominator += weights[y[valid]].sum().item()
        guess = logits.argmax(-1)
        token += torch.bincount(
            y[valid] * len(LABELS) + guess[valid], minlength=token.numel()
        ).reshape_as(token)
        for actual, pred in zip(y.tolist(), guess.tolist()):
            ids = [i for i in actual if i != -100]
            gold, found = (
                {(a, b): indexes[c] for a, b, c in entities([LABELS[j] for j in seq])}
                for seq in (ids, pred[: len(ids)])
            )
            for pos in gold.keys() | found.keys():
                span[gold.get(pos, missing), found.get(pos, missing)] += 1
    return token, span, numerator, denominator


def measure(model, loader, device, weights):
    return metrics(*collect(model, loader, device, weights))


def metrics(token, span, numerator, denominator):
    return (
        {
            "accuracy": int(token.diag().sum()) / int(token.sum()),
            "loss": numerator / denominator,
            "token": summarize(token.roll((-1, -1), (0, 1)), LABELS[1:]),
            "entity": summarize(span, CATEGORIES),
        },
        token,
        span,
    )


def run(a):
    if a.batch < 1:
        raise ValueError("Batch must be positive")
    ck = a.checkpoint
    sessions = ck.parent / "sessions.json"
    if a.split:
        groups = json.loads(a.split.read_text(encoding="utf-8-sig"))
    elif sessions.exists():
        groups = json.loads(sessions.read_text(encoding="utf8"))[-1]["split"]
    else:
        groups = json.loads(Path("split.json").read_text(encoding="utf-8-sig"))
    device = torch.device("cuda" if not a.cpu and torch.cuda.is_available() else "cpu")
    state = torch.load(ck, map_location="cpu", weights_only=True)
    data, _ = dataset(a.input, groups, groups["train"])
    signature = fingerprint(data, groups)
    if state.get("fingerprint", signature) != signature:
        raise ValueError(
            "Dataset or split differs from checkpoint. Restore original data and split."
        )
    verified = bool(state.get("fingerprint"))
    if not verified:
        print(
            "WARNING: legacy checkpoint without dataset fingerprint. Verify split manually."
        )
    model, vocab = restore_state(state, device)
    epoch = state.get("epoch")
    del state
    counts = torch.bincount(
        torch.tensor([i for _, y in data["train"] for i in y]), minlength=len(LABELS)
    )
    weights = counts.float().clamp_min(1).rsqrt()
    out = a.out or ck.parent / "evaluation" / (ck.stem + "-" + a.partition)
    out.mkdir(parents=True, exist_ok=False)
    parts = {
        "train-validation": ("train", "validation"),
        "all": ("train", "validation", "test"),
    }.get(a.partition, (a.partition,))
    reports = {}
    stats = {}
    metadata = dict(
        checkpoint=str(ck), epoch=epoch, split=groups, fingerprint=signature,
        verified=verified, batch=a.batch, device=str(device),
    )
    for part in parts:
        folder = out / part if len(parts) > 1 else out
        folder.mkdir(exist_ok=True)
        print(f"Evaluating {part}: {len(data[part])} windows on {device}", flush=True)
        loader = DataLoader(
            data[part], batch_size=a.batch, collate_fn=partial(collate, vocab=vocab)
        )
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        stats[part] = collect(model, loader, device, weights)
        reports[part] = export_report(
            folder, stats[part], partition=part, windows=len(data[part]),
            seconds=time.perf_counter() - start,
            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20
            if device.type == "cuda" else None,
            **metadata,
        )
    if a.partition == "all":
        # Pool counts and loss terms, so no second inference pass is needed.
        pooled = tuple(sum(values) for values in zip(*stats.values()))
        folder = out / "overall"
        folder.mkdir()
        reports["overall"] = export_report(
            folder, pooled, partition="overall",
            windows=sum(r["windows"] for r in reports.values()),
            seconds=sum(r["seconds"] for r in reports.values()),
            peak_allocated_mib=max(r["peak_allocated_mib"] for r in reports.values())
            if device.type == "cuda" else None,
            **metadata,
        )
    if len(parts) == 1:
        return reports[a.partition]
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "partition",
                "windows",
                "loss",
                "token_accuracy",
                "entity_micro_f1",
                "entity_macro_f1",
                "entity_weighted_f1",
            ]
        )
        for part, r in reports.items():
            writer.writerow(
                [
                    part,
                    r["windows"],
                    r["loss"],
                    r["accuracy"],
                    *[r["entity"][m]["f1"] for m in ("micro", "macro", "weighted")],
                ]
            )
    return reports


def export_report(out, stats, **metadata):
    ck = Path(metadata["checkpoint"])
    report, token, span = metrics(*stats)
    report.update(metadata)
    for key, matrix, names in [
        ("token", token, LABELS),
        ("entity", span, [*CATEGORIES, "NONE"]),
    ]:
        with (out / (key + "_confusion.csv")).open(
            "w", newline="", encoding="utf-8-sig"
        ) as f:
            writer = csv.writer(f)
            writer.writerow(["actual / predicted", *names])
            for name, row in zip(names, matrix.tolist()):
                writer.writerow([name, *row])
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=["level", "label", "precision", "recall", "f1", "support"]
        )
        writer.writeheader()
        for level in ("token", "entity"):
            for name, row in report[level].items():
                writer.writerow({"level": level, "label": name, **row})
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(
        out,
        "Entity F1:",
        {k: report["entity"][k]["f1"] for k in ("micro", "macro", "weighted")},
    )
    from .visualize import render

    render(out, ck.parent / "history.json")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument(
        "--partition",
        choices=["train", "validation", "train-validation", "test", "all"],
        default="test",
    )
    p.add_argument("--input", type=Path, default=Path("data/contextual"))
    p.add_argument("--split", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--cpu", action="store_true")
    run(p.parse_args())
