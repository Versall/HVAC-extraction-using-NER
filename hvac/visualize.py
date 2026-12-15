"""Render NER reports offline without loading PyTorch or a checkpoint."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter


def canvas(width, height, title, note):
    fig = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(fig)
    fig.suptitle(title, fontsize=18, weight="bold", color="#142d46")
    ax = fig.subplots()
    ax.set_title(note, fontsize=10, pad=15, color="#476277")
    return fig, ax


def heatmap(path, kind, partition):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header, *rows = csv.reader(stream)
    names = header[1:]
    if not names or names != [row[0] for row in rows]:
        raise ValueError(f"Label matriks tidak sejajar di {path}")
    values = np.array([row[1:] for row in rows], dtype=int)
    if values.shape != (len(names), len(names)) or np.any(values < 0):
        raise ValueError(f"Matriks tidak valid di {path}")
    sums = values.sum(axis=1, keepdims=True)
    ratios = values / np.maximum(1, sums)
    size = 15 if len(names) > 10 else 10
    fig, ax = canvas(
        size + 2,
        size,
        f"Confusion matrix {kind}  ·  {partition}",
        "Angka menunjukkan jumlah kasus. Warna menunjukkan proporsi per baris.",
    )
    image = ax.imshow(ratios, vmin=0, vmax=1, cmap="Blues")
    fig.colorbar(image, ax=ax, shrink=0.65, format=PercentFormatter(1))
    ax.set_xticks(
        range(len(names)), names, rotation=45, ha="right", rotation_mode="anchor"
    )
    ax.set_yticks(range(len(names)), names)
    ax.set(xlabel="Prediksi", ylabel="Aktual")
    for (i, j), v in np.ndenumerate(values):
        ax.text(
            j,
            i,
            f"{v:,}" if v else "·",
            ha="center",
            va="center",
            fontsize=9,
            color="white" if ratios[i, j] > 0.58 else "#183554" if v else "#92a5b9",
        )
    fig.savefig(path.with_suffix(".png"), dpi=170)


def curves(history, out):
    rows = json.loads(history.read_text(encoding="utf-8-sig"))
    if not rows:
        print("Riwayat kosong. Belum ada epoch selesai.")
        return
    epochs = [r["epoch"] for r in rows]
    if epochs != sorted(set(epochs)):
        raise ValueError("Epoch harus unik dan berurutan")
    loss = [r["loss"] for r in rows]
    f1 = [r["validation"]["entity"]["micro"]["f1"] for r in rows]
    for name, y, title, axis, color in [
        ("training_loss", loss, "Training loss", "Weighted cross entropy", "#006f78"),
        ("validation_f1", f1, "Validation F1-score", "Entity micro F1", "#315ab7"),
    ]:
        is_f1 = name == "validation_f1"
        best = y.index(max(y) if is_f1 else min(y))
        note = (
            "Entity micro F1 tertinggi" if is_f1 else "Loss terendah"
        ) + f"  {y[best]:.4f}    ·    Epoch {epochs[best]}"
        fig, ax = canvas(9, 5, title, note)
        ax.plot(epochs, y, color=color, marker="o", lw=2.5)
        ax.scatter(
            epochs[best], y[best], s=110, color="#e87529", edgecolor="white", zorder=3
        )
        ax.set(xlabel="Epoch", ylabel=axis)
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce5ed")
        ax.margins(x=0.06, y=0.2)
        if len(epochs) <= 20:
            ax.set_xticks(epochs)
        else:
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=12))
        if is_f1:
            ax.set_ylim(-0.04, 1.06)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        if len(epochs) <= 10:
            for x, v in zip(epochs, y):
                ax.annotate(
                    f"{v:.4f}",
                    (x, v),
                    xytext=(0, 10),
                    textcoords="offset points",
                    ha="center",
                )
        fig.savefig(out / (name + ".png"), dpi=180)


def render(out, history):
    info = json.loads((out / "metrics.json").read_text(encoding="utf8"))
    for key, title in [("token", "token BIO"), ("entity", "entitas")]:
        heatmap(out / (key + "_confusion.csv"), title, info["partition"])
    if history.is_file():
        curves(history, out)
    else:
        print(f"Grafik epoch dilewati karena {history} tidak ditemukan.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    args = parser.parse_args()
    render(args.report, args.history)
