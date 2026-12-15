import hashlib
import json
import math
import os
import random
from functools import partial

import torch
from torch.utils.data import DataLoader
from transformers import BertConfig

from .data import CATEGORIES, LABELS, dataset, entities
from .model import CTE_NORM, HVACModel, collate, precision


def scores(counts, names):
    def prf(tp, fp, fn):
        return {
            "precision": tp / max(1, tp + fp),
            "recall": tp / max(1, tp + fn),
            "f1": 2 * tp / max(1, 2 * tp + fp + fn),
            "support": tp + fn,
        }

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
    return {
        "accuracy": correct / max(total, 1),
        "token": scores(token, token),
        "entity": scores(entity, entity),
    }


def atomic(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".pt":
        torch.save(obj, tmp)
    else:
        tmp.write_text(json.dumps(obj, indent=2), encoding="utf8")
    os.replace(tmp, path)


def fingerprint(data, groups):
    digest = hashlib.sha256(json.dumps(groups, sort_keys=True).encode())
    for key in ("train", "validation", "test"):
        digest.update(key.encode())
        for row in data[key]:
            digest.update(json.dumps(row, ensure_ascii=False).encode())
    return digest.hexdigest()


def train(args):
    if not all(math.isfinite(x) and x > 0 for x in (args.head_lr, args.bert_lr)):
        raise ValueError("Learning rates must be positive and finite")
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    random.seed(42)
    out = args.out
    latest = out / "last.pt"
    best_path = out / "best.pt"
    if args.resume and not latest.is_file():
        raise FileNotFoundError(latest)
    if not args.resume and out.exists() and not args.check:
        raise FileExistsError(f"Choose a new --out or use --resume: {out}")
    groups = json.loads(args.split.read_text(encoding="utf-8-sig"))
    selected = args.documents or groups["train"]
    data, vocab = dataset(args.input, args.split, selected)
    groups["train"] = selected
    signature = fingerprint(data, groups)
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    config = dict(
        split=groups,
        fingerprint=signature,
        cte_norm=CTE_NORM,
        device=str(device),
        windows={k: len(v) for k, v in data.items()},
        **{
            k: getattr(args, k)
            for k in (
                "batch",
                "accumulate",
                "epochs",
                "threads",
                "save_every",
                "patience",
                "head_lr",
                "bert_lr",
            )
        },
    )
    print(json.dumps(config, indent=2), flush=True)
    state = {}
    if args.resume:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state.get("cte_norm") != CTE_NORM:
            raise ValueError(
                "Resume requires an RMSNorm checkpoint. Start a new run with --out."
            )
        if (
            state["fingerprint"] != signature
            or state["labels"] != LABELS
            or state["vocab"] != vocab
        ):
            raise ValueError("Dataset or split changed. Use a new --out.")
        if state["best_epoch"] and not best_path.is_file():
            raise FileNotFoundError(best_path)
        if state["epoch"] >= args.epochs:
            raise ValueError("Set --epochs above the completed epoch count")
        if state["stale"] >= args.patience:
            raise ValueError("Early stopping reached. Increase --patience to continue.")
    if args.check:
        return
    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
    if (out / "STOP").exists():
        raise ValueError("Remove STOP before starting")
    epoch, offset = state.get("epoch", 0), state.get("offset", 0)
    step, stale = state.get("step", 0), state.get("stale", 0)
    history = state.get("history", [])
    best_epoch, best = state.get("best_epoch", 0), state.get("best", -1)
    loss_sum, batches = state.get("loss_sum", 0.0), state.get("batches", 0)
    config.update(start_epoch=epoch, start_offset=offset, start_step=step)
    sessions = state.get("sessions", []) + [config]
    model = (
        HVACModel(len(vocab), BertConfig.from_dict(state["config"]))
        if state
        else HVACModel(len(vocab))
    )
    if state:
        model.load_state_dict(state["model"])
    model.to(device)
    rates = (args.head_lr, args.bert_lr, args.head_lr)
    opt = torch.optim.AdamW(
        [
            {"params": m.parameters(), "lr": lr}
            for m, lr in zip((model.cte, model.bert, model.head), rates)
        ],
        weight_decay=0.01,
        foreach=False,
    )
    if state:
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        random.setstate(state["python_rng"])
        if device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])

    del state
    atomic(out / "sessions.json", sessions)
    if args.resume:
        (out / "test.json").unlink(missing_ok=True)
    pack = partial(collate, vocab=vocab)
    train_rows = data["train"]
    size = len(train_rows)
    counts = torch.bincount(
        torch.tensor([i for _, y in train_rows for i in y]), minlength=len(LABELS)
    ).float()
    loss_fn = torch.nn.CrossEntropyLoss(weight=counts.clamp_min(1).rsqrt().to(device))

    def evaluate_split(key):
        return evaluate(
            model,
            DataLoader(
                data[key],
                batch_size=args.batch,
                collate_fn=pack,
                generator=torch.Generator(),
            ),
            device,
        )

    def weights():
        return {
            "model": model.state_dict(),
            "vocab": vocab,
            "labels": LABELS,
            "config": model.bert.config.to_dict(),
            "annotation_source": "codex_context",
            "epoch": epoch,
            "fingerprint": signature,
            "cte_norm": CTE_NORM,
        }

    def save():
        atomic(
            latest,
            dict(
                **weights(),
                optimizer=opt.state_dict(),
                history=history,
                best=best,
                best_epoch=best_epoch,
                stale=stale,
                offset=offset,
                step=step,
                loss_sum=loss_sum,
                batches=batches,
                sessions=sessions,
                rng=torch.get_rng_state(),
                python_rng=random.getstate(),
                cuda_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None,
            ),
        )
        print(f"Saved {latest} epoch={epoch} offset={offset} step={step}", flush=True)

    while epoch < args.epochs and stale < args.patience:
        model.train()
        order = torch.randperm(
            size, generator=torch.Generator().manual_seed(42 + epoch)
        )
        loader = DataLoader(
            train_rows,
            batch_size=args.batch,
            sampler=order[offset:].tolist(),
            collate_fn=pack,
            generator=torch.Generator(),
        )
        n = len(loader)
        for j, (x, y) in enumerate(loader):
            if j % args.accumulate == 0:
                group_size = min(args.accumulate, n - j)
            with precision(device):
                logits = model(x.to(device))
                loss = loss_fn(logits.transpose(1, 2), y.to(device))
            loss_sum += loss.detach().item()
            batches += 1
            (loss / group_size).backward()
            offset += len(y)
            if (j + 1) % args.accumulate and j + 1 != n:
                continue
            # Schedule by consumed examples, independent of device and micro-batch size.
            progress = (epoch + (offset - 0.5 * len(y)) / size) / args.epochs
            factor = (
                progress / 0.1
                if progress < 0.1
                else 0.5 * (1 + math.cos(math.pi * (progress - 0.1) / 0.9))
            )
            for group, rate in zip(opt.param_groups, rates):
                group["lr"] = rate * factor
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0:
                print(
                    f"epoch={epoch + 1} rows={offset}/{size} step={step} loss={loss_sum / batches:.5f}",
                    flush=True,
                )
            stop = out / "STOP"
            if stop.exists() or (step % args.save_every == 0 and offset < size):
                save()
                if stop.exists():
                    stop.unlink()
                    return
        val = evaluate_split("validation")
        score = val["entity"]["micro"]["f1"]
        epoch += 1
        history.append({"epoch": epoch, "loss": loss_sum / batches, "validation": val})
        print(epoch, loss_sum / batches, score, flush=True)
        offset, loss_sum, batches = 0, 0.0, 0
        if score > best:
            best, best_epoch, stale = score, epoch, 0
            atomic(best_path, weights())
        else:
            stale += 1
        atomic(out / "history.json", history)
        save()
    opt.state.clear()
    winner = torch.load(best_path, map_location="cpu", weights_only=True)
    if (
        winner.get("cte_norm") != CTE_NORM
        or winner["epoch"] != best_epoch
        or winner["fingerprint"] != signature
    ):
        raise ValueError("Inconsistent best.pt and last.pt")
    model.load_state_dict(winner["model"])
    del winner
    report = evaluate_split("test")
    report.update(
        annotation_source="codex_context", split=groups, best_epoch=best_epoch
    )
    atomic(out / "test.json", report)
