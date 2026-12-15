import json
import random
from functools import partial

import torch
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from .data import CATEGORIES, LABELS, dataset, entities
from .model import HVACModel, collate, precision


def scores(counts, names):
    def prf(tp, fp, fn):
        return dict(
            precision=tp / max(1, tp + fp),
            recall=tp / max(1, tp + fn),
            f1=2 * tp / max(1, 2 * tp + fp + fn),
            support=tp + fn,
        )

    return {
        **{k: prf(*counts[k]) for k in names},
        "micro": prf(*map(sum, zip(*counts.values()))),
    }


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    token = {k: [0, 0, 0] for k in LABELS[1:]}
    entity = {k: [0, 0, 0] for k in CATEGORIES}
    correct = total = 0
    for x, y in loader:
        with precision(device):
            pred = model(x.to(device)).argmax(-1).cpu()
        for a, b in zip(y.tolist(), pred.tolist()):
            gold = [LABELS[i] for i in a if i != -100]
            guess = [LABELS[i] for i in b[: len(gold)]]
            total += len(gold)
            correct += sum(i == j for i, j in zip(gold, guess))
            for counter, fn in ((token, enumerate), (entity, entities)):
                truth, found = set(fn(gold)), set(fn(guess))
                for j, group in enumerate(
                    (truth & found, found - truth, truth - found)
                ):
                    for item in group:
                        if item[-1] != "O":
                            counter[item[-1]][j] += 1
    return dict(
        accuracy=correct / max(total, 1),
        token=scores(token, token),
        entity=scores(entity, entity),
    )


def train(args):
    random.seed(42)
    torch.manual_seed(42)
    data, vocab = dataset(args.input, args.split)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = {
        k: DataLoader(
            rows,
            batch_size=args.batch,
            shuffle=k == "train",
            collate_fn=partial(collate, vocab=vocab),
        )
        for k, rows in data.items()
    }
    model = HVACModel(len(vocab)).to(device)
    opt = torch.optim.AdamW(
        [
            dict(params=m.parameters(), lr=lr)
            for m, lr in [(model.cte, 1e-4), (model.bert, 2e-5), (model.head, 1e-4)]
        ],
        weight_decay=0.01,
    )
    n = len(loaders["train"])
    steps = ((n + 3) // 4) * args.epochs
    schedule = get_cosine_schedule_with_warmup(opt, round(0.1 * steps), steps)
    counts = torch.bincount(
        torch.tensor([i for _, y in data["train"] for i in y]), minlength=len(LABELS)
    ).float()
    loss_fn = torch.nn.CrossEntropyLoss(weight=counts.clamp_min(1).rsqrt().to(device))
    args.out.mkdir(parents=True, exist_ok=False)
    history = []
    best, stale = -1, 0
    checkpoint = args.out / "best.pt"
    for epoch in range(args.epochs):
        model.train()
        loss_sum = 0
        for j, (x, y) in enumerate(loaders["train"]):
            with precision(device):
                logits = model(x.to(device))
                loss = loss_fn(logits.transpose(1, 2), y.to(device))
            loss_sum += loss.detach().item()
            (loss / min(4, n - j // 4 * 4)).backward()
            if (j + 1) % 4 == 0 or j + 1 == n:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                schedule.step()
                opt.zero_grad(set_to_none=True)
        val = evaluate(model, loaders["validation"], device)
        score = val["entity"]["micro"]["f1"]
        print(epoch + 1, loss_sum / n, score, flush=True)
        history.append(dict(epoch=epoch + 1, loss=loss_sum / n, validation=val))
        (args.out / "history.json").write_text(json.dumps(history, indent=2))
        if score > best:
            best, stale = score, 0
            torch.save(
                dict(
                    model=model.state_dict(),
                    vocab=vocab,
                    labels=LABELS,
                    config=model.bert.config.to_dict(),
                    annotation_source="codex_context",
                    epoch=epoch + 1,
                ),
                checkpoint,
            )
        else:
            stale += 1
            if stale >= 5:
                break
    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
    )
    report = evaluate(model, loaders["test"], device)
    report.update(
        annotation_source="codex_context",
        split=json.loads(args.split.read_text(encoding="utf-8-sig")),
    )
    (args.out / "test.json").write_text(json.dumps(report, indent=2))
