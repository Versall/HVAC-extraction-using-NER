import csv
import json
import os
import re
import shutil
from collections import defaultdict

import pymupdf as pdf

FIELDS = [
    "document",
    "source_file",
    "page",
    "section",
    "sentence_id",
    "text",
    "quality_flag",
]


def ocr(page):
    import cv2
    import numpy as np
    import pytesseract as tess

    tess.pytesseract.tesseract_cmd = (
        os.getenv("TESSERACT_CMD")
        or shutil.which("tesseract")
        or r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    )
    pix = page.get_pixmap(dpi=300, colorspace=pdf.csGRAY)
    gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    img = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    data = tess.image_to_data(
        img, lang="eng", config="--oem 3 --psm 3", output_type=tess.Output.DICT
    )
    dx, dy = page.rect.width / img.shape[1], page.rect.height / img.shape[0]
    for i, word in enumerate(data["text"]):
        if word.strip():
            x, y, w, h, b, p, line, conf = (
                data[k][i]
                for k in [
                    "left",
                    "top",
                    "width",
                    "height",
                    "block_num",
                    "par_num",
                    "line_num",
                    "conf",
                ]
            )
            box = (
                pdf.Rect(x * dx, y * dy, (x + w) * dx, (y + h) * dy)
                * page.derotation_matrix
            )
            yield word.strip(), list(box), (b, p, line), float(conf)


def sentences(words):
    lines = defaultdict(list)
    for word, box, line, _ in words:
        for part in word.split():
            lines[line].append((part, box))
    pending = []
    prev = ()
    for key, parts in lines.items():
        if pending and (
            key[:-1] != prev[:-1]
            or not re.match(r"[a-z]", parts[0][0])
            or re.search(r"[.!?:;]$", pending[-1][0])
        ):
            yield pending
            pending = []
        for word, box in parts:
            if (
                pending
                and re.search(r"[.!?]$", pending[-1][0])
                and re.match("[A-Z0-9]", word)
            ):
                yield pending
                pending = []
            pending.append((word, box))
        prev = key
    if pending:
        yield pending


def extract(path, out, mode="auto", pages=None):
    out.mkdir(parents=True, exist_ok=True)
    base = out / path.name
    section = "Unknown"
    with (
        pdf.open(path) as doc,
        open(f"{base}.csv", "w", encoding="utf8", newline="") as f,
        open(f"{base}.jsonl", "w", encoding="utf8") as spans,
        open(f"{base}.txt", "w", encoding="utf8") as raw,
        open(f"{base}.pages.csv", "w", newline="") as report,
    ):
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        stats = csv.writer(report)
        stats.writerow(["page", "method", "characters", "mean_confidence", "sentences"])
        for page in doc:
            num = page.number + 1
            if pages and num not in pages:
                continue
            words = (
                [
                    (w[4], list(w[:4]), w[5:7], None)
                    for w in page.get_text("words", sort=True)
                ]
                if mode != "ocr"
                else []
            )
            scan = mode == "ocr" or (mode == "auto" and not words and page.get_images())
            if scan:
                words = list(ocr(page))
            conf = sum(w[3] for w in words) / len(words) if scan and words else None
            print(f"--- PAGE {num} ---", file=raw)
            count = chars = 0
            for count, parts in enumerate(sentences(words), 1):
                text = " ".join(w for w, _ in parts)
                print(text, file=raw)
                chars += len(text)
                if len(text) < 85 and re.match(
                    r"^(?:\d+(?:\.\d+)*[.)]?\s+)?(?:safety precautions|specifications?|troubleshooting|installation|maintenance|operation instructions|wiring diagram|disassembly|parts list|service diagnosis)\b",
                    text,
                    re.IGNORECASE,
                ):
                    section = text
                flag = (
                    "perlu_review_OCR"
                    if "�" in text or (conf is not None and conf < 75)
                    else "perlu_verifikasi_tabel"
                    if len(re.findall(r"\d+", text)) >= 4
                    else "normal"
                )
                row = dict(
                    zip(
                        FIELDS,
                        [
                            path.stem,
                            path.name,
                            num,
                            section,
                            f"{path.stem}:{num}:{count}",
                            text,
                            flag,
                        ],
                    )
                )
                writer.writerow(row)
                row["boxes"] = [[round(v, 2) for v in box] for _, box in parts]
                print(json.dumps(row, ensure_ascii=False), file=spans)
            stats.writerow([num, "ocr" if scan else "direct", chars, conf, count])
