import shutil
import tempfile
from pathlib import Path
import gdown


def download_pdfs_from_drive_folder(
    folder_url: str,
    output_dir: str = "hvac_files",
) -> None:
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    # Unduh ke folder sementara dulu agar file non-PDF bisa disaring bersih
    with tempfile.TemporaryDirectory() as tmp_dir:
        downloaded_paths = gdown.download_folder(
            url=folder_url,
            output=tmp_dir,
            quiet=False,
            use_cookies=False
        )

        if not downloaded_paths:
            print("Tidak ada file yang berhasil diunduh. Pastikan folder dapat diakses.")
            return

        pdf_count = 0
        tmp_root = Path(tmp_dir)

        for file_path_str in downloaded_paths:
            src_path = Path(file_path_str)
            if not src_path.is_file() or src_path.suffix.lower() != ".pdf":
                continue

            # Pertahankan struktur subfolder jika ada di dalam folder Drive
            rel_path = src_path.relative_to(tmp_root)
            dest_path = target_dir / rel_path
            dest_path.parent.mkdir(parents=True, exist_ok=True)

            shutil.move(str(src_path), str(dest_path))
            pdf_count += 1

    print(f"Selesai! {pdf_count} file PDF tersimpan di folder '{target_dir.resolve()}'.")


if __name__ == "__main__":
    FOLDER_URL = "https://drive.google.com/drive/folders/1QlYRFQpw_3xXAVunS3k-dDvpfetIro7B?usp=sharing"
    download_pdfs_from_drive_folder(folder_url=FOLDER_URL)