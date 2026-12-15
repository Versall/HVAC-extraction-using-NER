# Training NER untuk manual HVAC

Proyek ini melatih Character Transformer Encoder (CTE) dan BERT untuk mengenali tujuh kategori entitas HVAC. Panduan ini memakai Windows PowerShell. Mulai dari folder yang berisi setup.ps1. Semua contoh memakai jalur relatif terhadap folder proyek.

## 1. Siapkan setiap PC

Profil awal ditujukan untuk Intel Core i5-13450HX, RAM 12 GB dan NVIDIA RTX 4050 Laptop 6 GB. Mulai dengan batch 2 dan akumulasi 16. Kebutuhan memori dipengaruhi panjang teks dan aplikasi lain. Profil ini perlu diuji di GPU tujuan. Intel UHD tidak digunakan untuk CUDA.

1. Ekstrak ZIP ke folder pendek seperti C:\HVAC atau gunakan salinan Git yang sudah memuat data/contextual. Jangan menyalin .venv dari komputer lain.
2. Pasang uv dan driver NVIDIA yang kompatibel. Pastikan nvidia-smi menampilkan GPU. Sediakan koneksi internet untuk dependensi dan unduhan awal google-bert/bert-base-cased. Sisakan beberapa GB untuk model dan checkpoint per eksperimen, termasuk salinan sementara ketika menyimpan.
3. Jalankan perintah berikut satu per satu. Hentikan persiapan jika ada perintah yang gagal.

~~~powershell
Set-Location C:\HVAC
uv --version
nvidia-smi
.\setup.ps1
.\.venv\Scripts\python.exe audit.py
.\train.ps1 -Check
~~~

Setup memakai Python 3.12 dan uv.lock, memasang ulang PyTorch dengan backend otomatis, memeriksa CUDA dan menjalankan tes. Gunakan interpreter .venv langsung sesudah setup agar sinkronisasi ulang tidak mengganti build CUDA. Audit memeriksa seluruh 11 berkas anotasi dan menulis label_counts.csv. Opsi -Check memvalidasi pilihan data dan menampilkan jumlah potongan, perangkat, konfigurasi serta fingerprint tanpa mengunduh BERT atau menjalankan training. Periksa bahwa device menunjukkan cuda pada PC NVIDIA.

Untuk pengujian tanpa GPU, jalankan .\setup.ps1 -Cpu lalu gunakan -Cpu pada train.ps1. Training penuh di CPU dapat berlangsung lama. Data JSONL sudah tersedia sehingga tidak perlu PDF, OCR, atau Tesseract untuk training.

## Profil RTX 5060

Jalankan setup GPU dari bagian 1 di setiap PC. Skrip ini memakai pipeline CTE RMSNorm yang sama dengan train.ps1. Gunakan perintah berikut dari folder proyek.

~~~powershell
.\train-rtx5060.ps1 -Check
.\train-rtx5060.ps1 -Out runs/rtx5060
~~~

Periksa nama GPU, memori bebas, BF16 dan device saat -Check. Jika CUDA tidak terdeteksi, -Check hanya memeriksa data di CPU dan training akan ditolak. Gunakan -Gpu 1 untuk memilih perangkat CUDA kedua. Skrip menguji perkalian matriks dan backward kecil pada GPU sebelum training. Satu proses memakai satu GPU.

| VRAM bebas saat mulai | Batch awal | Akumulasi |
|---|---:|---:|
| Minimal 6144 MiB dan BF16 tersedia | 4 | 8 |
| Minimal 4096 MiB di luar kondisi di atas | 2 | 16 |
| Di bawah 4096 MiB | 1 | 32 |

Ini perkiraan awal. Jika memori tidak cukup, tutup aplikasi lain dan gunakan -Batch 2 atau -Batch 1. Tanpa -Accumulate, batch harus membagi 32. Default profil ini menyimpan last.pt setiap 500 pembaruan optimizer dan setiap akhir epoch. Parameter lain mengikuti bagian 3. Contoh dengan pilihan PDF dan resume setelah jeda pada bagian 4 berikut menggunakan folder eksperimen terpisah.

~~~powershell
$docs = @('3b1bf1.pdf', 'bc7a25.pdf')
.\train-rtx5060.ps1 -Documents $docs -Out runs/pair -Epochs 30
~~~

Setelah berhenti dan menyalin seluruh folder run, ulangi pilihan PDF dan split yang sama di PC berikutnya.

~~~powershell
$docs = @('3b1bf1.pdf', 'bc7a25.pdf')
.\train-rtx5060.ps1 -Resume -Documents $docs -Out runs/pair -Batch 2 -Epochs 30
~~~

## 2. Pilih dokumen

Default split.json membagi 11 PDF berdasarkan dokumen sumber. Sembilan PDF untuk training, satu untuk validasi dan satu untuk test. Hanya baris reviewed=true dengan annotation_source=codex_context yang masuk. Status ini menyatakan anotasi Codex tersedia. Kualitas semantik tetap memerlukan validasi manusia.

| Peran | Dokumen |
|---|---|
| Train | a06880.pdf |
| Train | 61ada5.pdf |
| Train | 7d77dc.pdf |
| Train | bc7a25.pdf |
| Train | CS(CU)-S9_12_18_24_28PKV_PAPAMY1303008CE.pdf |
| Train | 3b1bf1.pdf |
| Train | panasonic-inverter-ac_compress (1).pdf |
| Train | u8me2e8.pdf |
| Train | sm-fd(t)xs09-36lvju-rk(x)s09-36lvju.pdf |
| Validasi | f4bef9.pdf |
| Test | 25ae1b.pdf |

Gunakan nama PDF persis termasuk ekstensi dan huruf besar. Parameter -Documents hanya memilih dari kelompok train. Dokumen validasi dan test tetap terpisah. Contoh berikut memakai dua PDF untuk training.

~~~powershell
$docs = @('3b1bf1.pdf', 'panasonic-inverter-ac_compress (1).pdf')
.\train.ps1 -Documents $docs -Check
.\train.ps1 -Documents $docs -Epochs 1 -SaveEvery 100 -Out runs/trial
~~~

Untuk rancangan lain, salin split.json ke split.experiment.json, edit daftar train, validation, test lalu berikan -Split split.experiment.json. Setiap kelompok wajib berisi data dan nama PDF harus unik antar-kelompok. Pastikan kategori yang ingin dipelajari tersedia dalam data train. Memilih sedikit dokumen dapat menghilangkan sebagian kategori.

Untuk eksperimen 9/1/1 gunakan folder baru. Jangan gunakan -Documents jika ingin memakai kesembilan PDF latih. Pembagian dihitung menurut jumlah PDF, sehingga jumlah fragmen per kelompok tidak seimbang.

~~~powershell
.\train.ps1 -Check
.\train-rtx5060.ps1 -Out runs/split911
~~~

Untuk resume eksperimen lama, gunakan versi dataset dan urutan dokumen asli. Gunakan -Split split.complete.json untuk konfigurasi lama 5/1/1 atau -Split split.legacy-8-1-2.json untuk 8/1/2. Checkpoint dari pembagian lama tidak dapat dilanjutkan langsung dengan 9/1/1. Manual Daikin sebelumnya termasuk test dan sekarang masuk training. Skor test lama dan baru tidak dapat dibandingkan langsung.

## 3. Jalankan training utama

~~~powershell
.\train.ps1 -Out runs/rtx4050 -Batch 2 -Accumulate 16 -Epochs 30
~~~

Gunakan folder keluaran baru untuk tiap eksperimen. Skrip memakai satu perangkat aktif per proses. Untuk menjalankan beberapa eksperimen bersamaan di PC berbeda, berikan nama folder unik. Untuk meneruskan satu eksperimen secara bergantian, lihat bagian 4.

| Parameter | Default | Fungsi |
|---|---:|---|
| -Batch | 2 | Jumlah potongan per forward pass |
| -Accumulate | 16 | Jumlah batch sebelum pembaruan optimizer |
| -Epochs | 30 | Target total epoch, termasuk yang sudah selesai |
| -SaveEvery | 1000 | Interval penyimpanan dalam pembaruan optimizer |
| -Patience | 5 | Batas epoch berturut-turut tanpa kenaikan micro F1 validasi |
| -Threads | 4 | Thread komputasi CPU PyTorch |
| -BertLR | 0.00002 | Learning rate maksimum BERT |
| -HeadLR | 0.0001 | Learning rate maksimum CTE dan klasifikasi |
| -Out | runs/baseline | Folder eksperimen |
| -Split | split.json | Pembagian PDF |
| -Documents | Semua PDF train dalam split | Daftar PDF train |
| -Resume | Mati | Pulihkan last.pt dari folder -Out |
| -Cpu | Mati | Paksa CPU |
| -Check | Mati | Periksa data dan konfigurasi saja |

Batch efektif normal adalah Batch × Accumulate. Jika kehabisan VRAM, gunakan -Batch 1 -Accumulate 32. Pada GPU lebih besar, coba -Batch 4 -Accumulate 8. Ketiganya menargetkan 32 potongan per pembaruan. Kelompok terakhir bisa lebih kecil. Gunakan nvidia-smi untuk memantau VRAM. Terminal menampilkan progres setiap 50 pembaruan dan setelah menyimpan. Interval kecil mengurangi pekerjaan yang perlu diulang saat listrik terputus, tetapi meningkatkan aktivitas disk.

## 4. Jeda, pindah PC dan lanjutkan

Saat training berjalan, buka PowerShell kedua di folder proyek dan buat file STOP di folder run aktif.

~~~powershell
New-Item -ItemType File -Path .\runs\rtx4050\STOP
~~~

Tunggu sampai muncul pesan Saved dan proses keluar. Skrip memeriksa STOP setelah pembaruan optimizer, menyimpan last.pt lalu menghapus STOP. Bila sedang validasi, tunggu hingga pemeriksaan berikutnya. Jika proses terputus paksa, kemajuan sejak penyimpanan terakhir dapat hilang. Tanpa last.pt, jalankan ulang ke folder baru.

1. Salin kode, konfigurasi split, data yang sama dan seluruh folder runs/rtx4050 ketika proses sudah berhenti. Jangan menjalankan dua penulis pada folder yang sama. Simpan cadangan sebelum pindah.
2. Di PC baru jalankan setup seperti bagian 1. Bandingkan hasil Get-FileHash pada kedua PC untuk memastikan transfer lengkap. Jika best.pt sudah ada, sertakan juga berkas itu.
3. Ulangi pilihan -Split, -Documents dan parameter eksperimen sebelumnya. Jika menggunakan $docs, definisikan ulang di terminal baru. Nilai yang tidak diberikan mengikuti default skrip. Periksa sessions.json sebelum melanjutkan.

~~~powershell
Get-FileHash .\runs\rtx4050\last.pt -Algorithm SHA256
.\train.ps1 -Resume -Out runs/rtx4050 -Epochs 30 -Batch 1 -Accumulate 32 -Check
.\train.ps1 -Resume -Out runs/rtx4050 -Epochs 30 -Batch 1 -Accumulate 32
~~~

Untuk meneruskan contoh dua dokumen dari satu epoch sampai lima epoch, gunakan perintah berikut.

~~~powershell
$docs = @('3b1bf1.pdf', 'panasonic-inverter-ac_compress (1).pdf')
.\train.ps1 -Resume -Documents $docs -Epochs 5 -SaveEvery 100 -Out runs/trial
~~~

Training baru memakai RMSNorm pada CTE. Gunakan folder baru jika eksperimen lama memakai LayerNorm. Checkpoint LayerNorm lama dapat dipakai untuk prediksi. Resume training memerlukan last.pt dengan cte_norm bernilai rmsnorm-post-v1.

last.pt menyimpan bobot, AdamW, posisi dalam epoch, penghitung langkah, status early stopping, generator acak, riwayat dan konfigurasi. Urutan sampel dibentuk kembali dari seed dan epoch. Jadwal warmup dan cosine dihitung dari posisi data serta target epoch. Mengubah target epoch, learning rate, perangkat atau batch dapat mengubah hasil. Perubahan split, urutan daftar PDF, token, label atau kosakata yang mengubah fingerprint ditolak. Gunakan versi data awal atau mulai run baru. Model lama yang hanya memiliki best.pt dapat digunakan untuk prediksi, tetapi tidak cukup untuk resume.

Jika early stopping sudah tercapai, naikkan -Patience di atas jumlah epoch tanpa perbaikan untuk melanjutkan. Jika target sudah tercapai, naikkan -Epochs. Bila ada STOP tertinggal sesudah gangguan, pastikan proses lama sudah berhenti dan hapus file STOP sebelum melanjutkan.

## 5. Hasil, pemulihan dan Git

| Berkas di folder run | Isi |
|---|---|
| sessions.json | Konfigurasi dan posisi awal setiap sesi |
| last.pt | Checkpoint untuk resume berkala dan pada akhir epoch |
| best.pt | Bobot dengan micro F1 entitas validasi terbaik sejak epoch pertama selesai |
| history.json | Loss dan metrik validasi per epoch |
| test.json | Evaluasi model terbaik setelah training berakhir |

Pisahkan eksperimen percobaan dari hasil penelitian. Pilih konfigurasi dengan validasi dan hindari memakai test berulang kali untuk memilih parameter. Bila CUDA tidak tersedia, periksa driver dengan nvidia-smi, jalankan ulang setup GPU dan pastikan Python berasal dari .venv. Jika RAM terbatas, tutup aplikasi lain dan coba subset dokumen kecil. Jika checkpoint tidak cocok, periksa salinan folder, split dan fingerprint sebelum memulai ulang.

Git mengizinkan data/contextual/*.jsonl. PDF asli, antrean, hasil ekstraksi, data rule-based lama, .venv dan checkpoint lokal tetap diabaikan. Git tidak otomatis menambahkan berkas baru. Periksa daftar berikut sebelum commit. Pastikan distribusi data diizinkan sebelum mengunggah repositori.

~~~powershell
git status --short --untracked-files=all -- data/contextual
git add -- data/contextual/*.jsonl
git diff --cached --stat
~~~

## Anotasi kontekstual

Gunakan data/contextual untuk training. Dataset ini memuat 532.759 kemunculan dari 55.694 teks unik yang sudah diberi keputusan kontekstual oleh agen Codex. Banyak potongan tabel berupa angka berulang. Sebanyak 61.412 baris berisi 78.612 entitas. Setiap baris menyimpan text, tokens, labels dan lokasi sumber. Atribut reviewed=true berarti keputusan anotasi Codex tersedia, termasuk pengulangan teks yang sama. Atribut ini tidak menjamin validasi manusia atau bahwa tiap kemunculan dibaca tersendiri.

Antrean 11 dokumen sudah kosong. Status selesai mencakup fragmen yang diekstrak dan memiliki token. Label mengikuti teks asli termasuk jika ekstraksi tabel atau OCR perlu diverifikasi. Simpan anotasi baru dalam JSONL sesuai dokumen sumber dengan annotation_source bernilai codex_context untuk hasil Codex. Periksa kembali kecocokan teks asli, indeks token dan halaman sebelum memindahkan baris dari antrean. Jalankan audit.py setelah koreksi.

Urutan label mengikuti token. O berarti di luar entitas. B- menandai token pertama, I- menandai kelanjutan kategori yang sama. Tujuh kategori adalah COMPONENT, REFRIGERANT, PRESSURE_UNIT, TEMPERATURE_UNIT, POWER_UNIT, ENERGY_UNIT, CAPACITY_UNIT. Pada frasa Total capacity(kW) / Input power(W), kW menyatakan kapasitas dan W menyatakan daya. Angka dan satuan yang menyatu seperti 28°C tetap satu token.

Pembagian utama 9/1/1 berdasarkan PDF ada di split.json. Semua bagian memuat tujuh kategori. Banyak teks berulang lintas bagian dan label masih didominasi O. Skor evaluasi awal berisiko terlalu optimistis. Periksa variasi konteks dan validasi manusia untuk pengujian penelitian. Jangan mencampur dengan dataset lama data/labeled.

## Arsitektur dan keluaran

Tokenizer berbasis aturan mempertahankan simbol teknis. Vocabulary Unicode dibentuk dari data training dan karakter dasar HVAC. CTE memakai [REP], maksimum 64 karakter per token, dimensi 128, posisi absolut, dua lapisan Transformer dengan empat head dan FFN 512. Setiap lapisan CTE memakai RMSNorm (dimensi 128, epsilon 1e-6) setelah penjumlahan residual pada self-attention dan feed-forward. Dua lapisan menghasilkan empat RMSNorm dengan skala yang dipelajari. BERT mempertahankan LayerNorm pretrained. Proyeksi ke 768 masuk ke BERT melalui inputs_embeds dengan CLS dan SEP. Maksimum 510 token per potongan. Head linear 15 kelas, softmax, argmax dan perbaikan I- tanpa B- saat membentuk entitas.

AdamW memakai LR 1e-4 untuk CTE dan head serta 2e-5 untuk BERT. Bobot loss adalah invers akar frekuensi kelas training. Warmup 10%, cosine decay, clipping 1, seed 42, BF16 jika didukung dan FP32 untuk perangkat lainnya. Default batch 2 dengan akumulasi 16 langkah, maksimum 30 epoch dan patience 5 berdasarkan micro F1 entitas validasi.

runs/baseline memuat best.pt, history.json dan test.json. Evaluasi melaporkan precision, recall, F1 dan support per kelas serta micro tanpa O. Accuracy token mencakup O. Pencocokan entitas mensyaratkan batas dan kategori sama.

## Prediksi PDF

```powershell
.\.venv\Scripts\python.exe -m hvac predict --input "C:\manual.pdf" --checkpoint runs/baseline/best.pt --out runs/manual
```

Hasil berupa entities.csv, summary.json dan highlighted.pdf. Offset start inklusif dan end eksklusif terhadap text. Sorotan memakai kotak kata PDF atau OCR sehingga tanda baca yang menempel bisa ikut tersorot. Confidence adalah rata-rata probabilitas token.

## Ekstraksi ulang opsional

Di komputer asal PDF berada di data/raw. Untuk PDF pindai pasang Tesseract dengan bahasa eng. Jika di luar PATH, atur $env:TESSERACT_CMD ke lokasi tesseract.exe. Mode auto memakai OCR pada halaman bergambar tanpa teks. Halaman dengan lapisan teks rusak mungkin memerlukan --mode ocr. OCR memakai 300 dpi, grayscale, bicubic 1,5 kali dan CLAHE. Untuk mengekstrak ulang jalankan .\prepare.ps1 -Extraction data/new_extracted. Perintah ini hanya menghasilkan teks dan koordinat. Anotasi dilakukan terpisah setelah membaca konteks.

Catatan validasi 25ae1b.pdf (test). Pada halaman 239–248, judul satuan bersama `unit : kW` mencakup kapasitas dan konsumsi daya. Anotasi mempertahankan POWER_UNIT untuk 10 fragmen tersebut. Tinjau sebelum evaluasi karena BIO hanya menyimpan satu kategori per token.
