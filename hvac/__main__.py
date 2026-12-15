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
            p.add_argument("--batch", type=positive, default=8)
        if command == "predict":
            p.add_argument("--checkpoint", type=Path, default="runs/baseline/best.pt")
        if command == "train":
            p.add_argument("--epochs", type=positive, default=30)
            p.add_argument("--split", type=Path, default="split.json")

            p.add_argument("--require-cuda", action="store_true")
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
