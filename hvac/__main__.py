import argparse
from pathlib import Path


def positive(s):
    n = int(s)
    if n < 1:
        raise argparse.ArgumentTypeError("Must be positive")
    return n


def main():
    parser = argparse.ArgumentParser(description="HVAC NER")
    cmds = parser.add_subparsers(dest="cmd", required=True)
    for command, src, dest in [
        ("extract", "data/raw", "data/extracted"),
        ("train", "data/contextual", "runs/baseline"),
        ("predict", None, None),
    ]:
        p = cmds.add_parser(command)
        if command == "predict":
            source = p.add_mutually_exclusive_group(required=True)
            source.add_argument("--input", type=Path, help="File PDF")
            source.add_argument("--test", action="store_true", help="Gunakan JSONL test")
            weights = p.add_mutually_exclusive_group()
            weights.add_argument("--checkpoint", type=Path)
            weights.add_argument("--run", type=Path, help="Folder berisi best.pt")
            p.add_argument("--data", type=Path, help="Folder JSONL untuk --test")
        else:
            p.add_argument("--input", type=Path, default=src)
        p.add_argument("--out", type=Path, default=dest)
        if command in ("extract", "predict"):
            p.add_argument("--mode", choices=["auto", "direct", "ocr"], default="auto")
        if command in ("train", "predict"):
            p.add_argument(
                "--batch", type=positive, default=2 if command == "train" else None
            )
        if command == "train":
            p.add_argument("--epochs", type=positive, default=30)
            p.add_argument("--split", type=Path, default="split.json")

            p.add_argument("--documents", nargs="+")
            p.add_argument("--resume", action="store_true")
            p.add_argument("--check", action="store_true")
            p.add_argument("--threads", type=positive, default=4)
            p.add_argument("--save-every", type=positive, default=1000)
            p.add_argument("--patience", type=positive, default=5)
            p.add_argument("--accumulate", type=positive, default=16)
            p.add_argument("--bert-lr", type=float, default=2e-5)
            p.add_argument("--head-lr", type=float, default=1e-4)
            devices = p.add_mutually_exclusive_group()
            devices.add_argument("--require-cuda", action="store_true")
            devices.add_argument("--cpu", action="store_true")
    a = parser.parse_args()
    if a.cmd == "predict":
        if a.test:
            if a.mode != "auto":
                parser.error("--mode hanya untuk PDF")
            a.input = a.data or Path("data/contextual")
        elif a.data or not a.input.is_file():
            parser.error("Gunakan --input dengan file PDF, atau --test untuk --data")
        run = a.run or Path("runs/rtx5060_batch96" if a.test else "runs/baseline")
        a.checkpoint = a.checkpoint or run / "best.pt"
        a.batch = a.batch or (16 if a.test else 8)
        a.out = a.out or (
            a.checkpoint.parent / "prediction/test_jsonl" if a.test else Path("runs/prediction")
        )
    if not a.input.exists():
        parser.error(f"Input missing: {a.input}")
    if a.cmd == "extract":
        from .extract import extract

        files = sorted(a.input.glob("*.pdf")) if a.input.is_dir() else [a.input]
        if not files:
            parser.error("No PDFs")
        for path in files:
            print(path.name, flush=True)
            extract(path, a.out, a.mode)
    elif a.cmd == "train":
        import torch

        if a.require_cuda and not torch.cuda.is_available():
            parser.error("CUDA unavailable. Check driver and PyTorch build.")
        from .train import train

        train(a)
    else:
        from .predict import infer

        infer(a)


if __name__ == "__main__":
    main()
