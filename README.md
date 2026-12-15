# HVAC extraction using NER

Model PyTorch untuk manual HVAC berbahasa Inggris. Paket training berisi kode, 11 JSONL anotasi kontekstual parsial dan 11 JSONL antrean. Dataset tidak dilacak Git. Gunakan ZIP untuk pindah PC. PDF sumber dan hasil ekstraksi lengkap tetap di komputer asal.

## PC training Windows dengan NVIDIA

Pasang uv dan driver NVIDIA. Ekstrak ZIP ke folder pendek, misalnya C:\HVAC. Buka PowerShell dari folder yang berisi setup.ps1. Internet diperlukan untuk dependensi dan unduhan awal google-bert/bert-base-cased.

```powershell
.\setup.ps1
.\.venv\Scripts\python.exe audit.py
.\train.ps1
```

Setup menyinkronkan uv.lock dan memasang ulang torch 2.15.0 dengan backend otomatis. Pemeriksaan CUDA wajib lulus untuk train.ps1. Gunakan interpreter di .venv secara langsung agar sinkronisasi ulang tidak mengganti build GPU. Untuk uji CPU gunakan .\setup.ps1 -Cpu dan jalankan Python langsung. Tesseract tidak diperlukan jika memakai JSONL yang disertakan.

Untuk percobaan satu epoch gunakan .\train.ps1 -Epochs 1 -Out runs/trial. Gunakan folder baru untuk setiap eksperimen. Jika VRAM tidak cukup, kecilkan -Batch menjadi 4 atau 2. Akumulasi gradien tetap 4 langkah.

## Anotasi kontekstual parsial

Gunakan data/contextual untuk training. Dataset ini memuat 386.806 kemunculan dari 3.545 teks unik yang sudah diberi keputusan kontekstual oleh agen Codex. Banyak potongan tabel berupa angka berulang. Sebanyak 20.746 baris berisi 26.287 entitas. Setiap baris menyimpan text, tokens, labels dan lokasi sumber. Atribut reviewed=true berarti keputusan anotasi Codex tersedia, termasuk pengulangan teks yang sama. Atribut ini tidak menjamin validasi manusia atau bahwa tiap kemunculan dibaca tersendiri.

Sebanyak 145.953 fragmen lainnya berada di data/pending tanpa label. Data tersebut dikecualikan dari training. Jangan mengisi fragmen yang belum diperiksa dengan O. Simpan anotasi baru dalam JSONL sesuai dokumen sumber dengan annotation_source bernilai codex_context untuk hasil Codex. Periksa kembali kecocokan teks asli, indeks token dan halaman sebelum memindahkan baris dari antrean. Jalankan audit.py setelah koreksi.

Urutan label mengikuti token. O berarti di luar entitas. B- menandai token pertama, I- menandai kelanjutan kategori yang sama. Tujuh kategori adalah COMPONENT, REFRIGERANT, PRESSURE_UNIT, TEMPERATURE_UNIT, POWER_UNIT, ENERGY_UNIT, CAPACITY_UNIT. Pada frasa Total capacity(kW) / Input power(W), kW menyatakan kapasitas dan W menyatakan daya. Angka dan satuan yang menyatu seperti 28°C tetap satu token.

Pembagian 8/1/2 berdasarkan PDF ada di split.json. Semua bagian memuat tujuh kategori. Banyak teks berulang lintas bagian dan label masih didominasi O. Skor evaluasi awal berisiko terlalu optimistis. Periksa variasi konteks dan validasi manusia untuk pengujian penelitian. Jangan mencampur dengan dataset lama data/labeled.

## Arsitektur dan keluaran

Tokenizer berbasis aturan mempertahankan simbol teknis. Vocabulary Unicode dibentuk dari data training dan karakter dasar HVAC. CTE memakai [REP], maksimum 64 karakter per token, dimensi 128, posisi absolut, dua lapisan Transformer dengan empat head dan FFN 512. Proyeksi ke 768 masuk ke BERT melalui inputs_embeds dengan CLS dan SEP. Maksimum 510 token per potongan. Head linear 15 kelas, softmax, argmax dan perbaikan I- tanpa B- saat membentuk entitas.

AdamW memakai LR 1e-4 untuk CTE dan head serta 2e-5 untuk BERT. Bobot loss adalah invers akar frekuensi kelas training. Warmup 10%, cosine decay, clipping 1, seed 42, BF16 jika didukung dan FP32 untuk perangkat lainnya. Default batch 8, maksimum 30 epoch dan patience 5 berdasarkan micro F1 entitas validasi.

runs/baseline memuat best.pt, history.json dan test.json. Evaluasi melaporkan precision, recall, F1 dan support per kelas serta micro tanpa O. Accuracy token mencakup O. Pencocokan entitas mensyaratkan batas dan kategori sama.

## Prediksi PDF

```powershell
.\.venv\Scripts\python.exe -m hvac predict --input "C:\manual.pdf" --checkpoint runs/baseline/best.pt --out runs/manual
```

Hasil berupa entities.csv, summary.json dan highlighted.pdf. Offset start inklusif dan end eksklusif terhadap text. Sorotan memakai kotak kata PDF atau OCR sehingga tanda baca yang menempel bisa ikut tersorot. Confidence adalah rata-rata probabilitas token.

## Ekstraksi ulang opsional

Di komputer asal PDF berada di data/raw. Untuk PDF pindai pasang Tesseract dengan bahasa eng. Jika di luar PATH, atur $env:TESSERACT_CMD ke lokasi tesseract.exe. Mode auto memakai OCR pada halaman bergambar tanpa teks. Halaman dengan lapisan teks rusak mungkin memerlukan --mode ocr. OCR memakai 300 dpi, grayscale, bicubic 1,5 kali dan CLAHE. Untuk mengekstrak ulang jalankan .\prepare.ps1 -Extraction data/new_extracted. Perintah ini hanya menghasilkan teks dan koordinat. Anotasi dilakukan terpisah setelah membaca konteks.
