import time
from pathlib import Path

from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.pipeline_options import VlmPipelineOptions, vlm_model_specs
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.pipeline.vlm_pipeline import VlmPipeline


def test_single_page(
    pdf_path: str = "hvac_files/CS(CU)-S9_12_18_24_28PKV_PAPAMY1303008CE.pdf",
    page_no: int = 1,
) -> None:
    target = Path(pdf_path)
    if not target.exists():
        pdfs = sorted(Path("hvac_files").glob("*.pdf"))
        if not pdfs:
            print("Tidak ada file PDF di folder 'hvac_files'.")
            return
        target = pdfs[0]

    print(f"File uji : {target.name}")
    print(f"Halaman  : {page_no} saja")

    t0 = time.perf_counter()
    print("Menyiapkan VlmPipeline Granite Docling...")
    pipeline_options = VlmPipelineOptions(
        vlm_options=vlm_model_specs.GRANITEDOCLING_TRANSFORMERS,
    )
    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_cls=VlmPipeline,
                pipeline_options=pipeline_options,
            ),
        }
    )
    print(f"Converter siap dalam {time.perf_counter() - t0:.2f} detik.")

    t1 = time.perf_counter()
    print(f"Mengonversi halaman {page_no}... (mohon tunggu)")
    conv_result = converter.convert(
        source=str(target),
        page_range=(page_no, page_no),
    )
    elapsed = time.perf_counter() - t1

    if conv_result.status != ConversionStatus.SUCCESS:
        print(f"Gagal mengonversi halaman {page_no} (status: {conv_result.status}).")
        return

    md_text = conv_result.document.export_to_markdown()
    print(f"Selesai memproses halaman {page_no} dalam {elapsed:.2f} detik.")
    print("-" * 60)
    print(md_text[:1500] if md_text else "[Kosong / tidak ada teks Markdown terdeteksi]")
    print("-" * 60)
    print(f"Total panjang karakter Markdown: {len(md_text)}")


if __name__ == "__main__":
    test_single_page()
    

