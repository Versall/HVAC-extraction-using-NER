import json
import re
from pathlib import Path

from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.pipeline_options import VlmPipelineOptions, vlm_model_specs
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.pipeline.vlm_pipeline import VlmPipeline


def split_sentences_from_markdown(md_text: str) -> list[str]:
    """Membersihkan sintaks Markdown ringan lalu memecah teks menjadi kalimat."""
    text = re.sub(r"^#+\s*", "", md_text, flags=re.MULTILINE)
    text = re.sub(r"\*\*|__|`|~~", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    raw_sentences = re.split(r"(?<!\d)(?<=[.!?])\s+(?=[A-Z0-9])", text)
    sentences: list[str] = []
    for sent in raw_sentences:
        s = sent.strip()
        if len(s.split()) >= 5 and not s.isupper():
            sentences.append(s)
    return sentences


def build_granite_converter() -> DocumentConverter:
    """Membentuk DocumentConverter dengan pipeline VLM Granite Docling."""
    pipeline_options = VlmPipelineOptions(
        vlm_options=vlm_model_specs.GRANITEDOCLING_TRANSFORMERS,
    )
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_cls=VlmPipeline,
                pipeline_options=pipeline_options,
            ),
        }
    )


def extract_hvac_dataset(
    input_dir: str = "hvac_files",
    output_jsonl: str = "hvac_ner_dataset.jsonl",
    output_txt: str = "hvac_ner_dataset.txt",
) -> None:
    pdf_files = sorted(Path(input_dir).glob("*.pdf"))
    if not pdf_files:
        print(f"Tidak ada file PDF ditemukan di folder '{input_dir}'.")
        return

    converter = build_granite_converter()
    seen: set[str] = set()
    records: list[dict] = []

    for pdf_path in pdf_files:
        print(f"Memproses {pdf_path.name} dengan Granite Docling...")
        conv_result = converter.convert(source=str(pdf_path))
        if conv_result.status != ConversionStatus.SUCCESS:
            print(f"Gagal memproses {pdf_path.name} (status: {conv_result.status}).")
            continue

        md_content = conv_result.document.export_to_markdown()
        for sentence in split_sentences_from_markdown(md_content):
            norm_key = sentence.lower()
            if norm_key in seen:
                continue
            seen.add(norm_key)

            records.append(
                {
                    "text": sentence,
                    "meta": {
                        "source": pdf_path.name,
                        "extractor": "granite-docling",
                    },
                }
            )

    with open(output_jsonl, "w", encoding="utf-8") as f_jsonl:
        for rec in records:
            f_jsonl.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with open(output_txt, "w", encoding="utf-8") as f_txt:
        for rec in records:
            f_txt.write(rec["text"] + "\n")

    print(
        f"Selesai! {len(records)} kalimat tersimpan ke '{output_jsonl}' dan '{output_txt}'."
    )


if __name__ == "__main__":
    extract_hvac_dataset()