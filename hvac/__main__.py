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
        ("predict", None, "runs/prediction"),
    ]:
        p = cmds.add_parser(command)
        p.add_argument("--input", type=Path, default=src, required=src is None)
        p.add_argument("--out", type=Path, default=dest)
        if command in ("extract", "predict"):
            p.add_argument("--mode", choices=["auto", "direct", "ocr"], default="auto")
        if command in ("train", "predict"):
            p.add_argument(
                "--batch", type=positive, default=2 if command == "train" else 8
            )
        if command == "predict":
            p.add_argument("--checkpoint", type=Path, default="runs/baseline/best.pt")
        if command == "train":
            p.add_argument("--epochs", type=positive, default=30)
            p.add_argument("--split", type=Path, default="split.complete.json")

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
