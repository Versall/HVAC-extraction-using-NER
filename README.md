# HVAC Extraction Using NER (Granite Docling)

Repositori ini berisi alur kerja lokal untuk mengunduh dokumen PDF manual/spesifikasi HVAC ke `hvac_files/`, mengekstraksi teks dengan **Granite Docling** (`docling`) menggunakan **uv**, lalu menyiapkan dataset kalimat (`JSONL` dan `TXT`) untuk anotasi *Named Entity Recognition* (NER).

---

## 1. Instalasi `uv`

### macOS & Linux
```bash
curl -LsSf [https://astral.sh/uv/install.sh](https://astral.sh/uv/install.sh) | sh
```
atau via Homebrew:
```bash
brew install uv
```

### Windows (PowerShell)
```powershell
powershell -ExecutionPolicy ByPass -c "irm [https://astral.sh/uv/install.ps1](https://astral.sh/uv/install.ps1) | iex"
```
atau via WinGet / Scoop:
```powershell
winget install --id=astral-sh.uv -e
scoop install main/uv
```

Verifikasi instalasi:
```bash
uv --version
```

---

## 2. Penyiapan Lingkungan & Dependensi

Karena `pyproject.toml` dan `uv.lock` sudah tersedia, pasang seluruh dependensi terkunci langsung dengan:

```bash
uv sync --locked
```

Dependensi utama yang dipakai pada alur ini:
* `docling` — konversi dokumen PDF dan *pipeline* VLM **Granite Docling**.
* `gdown` — pengunduhan berkas/folder dari Google Drive.
* `transformers` dan `accelerate` — dukungan inferensi model Hugging Face.

---

## 3. Struktur Repositori

```text
HVAC-extraction-using-NER/
├── .venv/
├── .python-version
├── pyproject.toml
├── uv.lock
├── .gitignore
├── README.md
├── src/                      # Direktori opsional untuk modul lanjutan
├── download_hvac.py        # Skrip unduh PDF dari Google Drive ke hvac_files/
├── extract_hvac.py         # Skrip ekstraksi teks lokal berbasis Granite Docling
├── hvac_files/             # Folder input dokumen PDF HVAC
├── hvac_ner_dataset.jsonl  # Keluaran kalimat + metadata per baris
└── hvac_ner_dataset.txt    # Keluaran teks polos (1 kalimat per baris)
```

Folder `src/` bersifat opsional untuk saat ini karena `download_hvac.py` dan `extract_hvac.py` dijalankan langsung dari *root*.

---

## 4. Unduh Dokumen PDF ke `hvac_files/`

Pastikan folder Google Drive target dapat diakses lewat tautan, lalu jalankan:

```bash
uv run --no-sync download_hvac.py
```

---

## 5. Ekstraksi Teks dengan Granite Docling

Setelah berkas PDF ada di `hvac_files/`, jalankan:

```bash
uv run --no-sync extract_hvac.py
```

Skrip akan memproses PDF secara lokal dan menghasilkan `hvac_ner_dataset.jsonl` serta `hvac_ner_dataset.txt`.

---

## 6. Tahap Berikutnya: Anotasi & Pelatihan NER

1. **Cek Hasil Ekstraksi:** Periksa `hvac_ner_dataset.jsonl` untuk memastikan angka satuan dan kode refrigeran terbaca dengan baik.
2. **Anotasi Entitas:** Gunakan `hvac_ner_dataset.jsonl` pada alat anotasi (seperti Label Studio atau Doccano) untuk melabeli entitas domain HVAC.
3. **Pelatihan & Evaluasi NER:** Latih model NER dari data berlabel dan evaluasi metrik *Precision*, *Recall*, dan *F1-score*.