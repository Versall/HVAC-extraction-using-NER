# Training NER untuk manual HVAC

Proyek ini melatih Character Transformer Encoder (CTE) dan BERT untuk mengenali tujuh kategori entitas HVAC. Panduan ini memakai Windows PowerShell. Mulai dari folder yang berisi setup.ps1. Semua contoh memakai jalur relatif terhadap folder proyek.

## 1. Persiapan Windows dari awal

**PC baru** — Ikuti bagian 1.1 sampai 1.6. Setelah pemeriksaan lulus, pilih satu perintah training di bagian 1.7. Contoh training di bagian lain adalah alternatif. Setiap perintah tanpa -Check dapat memulai eksperimen baru.

**PC yang sudah disiapkan** — Langsung ke bagian 1.8. Untuk melanjutkan checkpoint dari PC lain, baca bagian 4.

Jalankan perintah satu per satu di PowerShell. Jika terjadi kesalahan, selesaikan dulu sebelum melanjutkan. Gunakan terminal biasa dengan akun yang akan menjalankan training. Siapkan ruang kosong untuk dependensi, unduhan BERT, dataset dan checkpoint. Pada uji lokal, last.pt sekitar 1,3 GB dan best.pt sekitar 433 MB. Saat menyimpan, skrip juga membutuhkan ruang untuk file sementara.

### 1.1 Instal uv dan Git

Buka menu Start, cari PowerShell dan periksa apakah uv sudah tersedia.

~~~powershell
uv --version
~~~

Jika versi muncul, lanjutkan ke langkah berikutnya. Jika perintah belum dikenal, pasang uv melalui WinGet sesuai [panduan instalasi resmi uv](https://docs.astral.sh/uv/getting-started/installation/).

~~~powershell
winget --version
winget install --id=astral-sh.uv -e
~~~

Jika WinGet belum tersedia, pasang atau perbarui App Installer dari Microsoft Store, atau ikuti opsi Windows di panduan resmi tadi. Untuk mengambil kode lewat Git, pasang Git jika belum ada. Pengguna ZIP dapat melewati langkah Git.

~~~powershell
winget install --id Git.Git -e
~~~

Tutup lalu buka kembali PowerShell agar perubahan PATH terbaca. Jika memakai terminal VS Code, buka ulang VS Code juga.

~~~powershell
Get-Command uv
uv --version
~~~

### 1.2 Ambil proyek dan periksa folder

Pilih **satu** cara. Contoh berikut memakai folder HVAC di direktori pengguna. Jika proyek sudah tersedia, langsung buka folder yang memuat setup.ps1. Gunakan tanda kutip pada jalur yang mengandung spasi.

**Git** — Jalankan hanya untuk salinan baru. Pastikan revisi repositori sudah memuat skrip dan data yang diperlukan.

~~~powershell
git --version
Set-Location $HOME
git clone https://github.com/Versall/HVAC-extraction-using-NER.git HVAC
Set-Location "$HOME\HVAC"
git log -1 --oneline
~~~

**ZIP** — Ekstrak arsip proyek lengkap ke folder kosong. Contoh ini memakai paket 9/1/1 yang disimpan di Downloads. Sesuaikan nama file jika berbeda.

~~~powershell
Expand-Archive -LiteralPath "$HOME\Downloads\HVAC-NER-911.zip" -DestinationPath "$HOME\HVAC"
Set-Location "$HOME\HVAC"
~~~

Periksa isi proyek sebelum instalasi.

~~~powershell
Get-Location
Get-Item .\setup.ps1, .\train.ps1, .\train-rtx5060.ps1, .\pyproject.toml, .\uv.lock, .\split.json
(Get-ChildItem .\data\contextual -File -Filter *.jsonl).Count
Get-Content .\split.json
~~~

Jumlah berkas JSONL harus 11. Pastikan split.json memuat 9 PDF train, 1 validation dan 1 test. Jika setup.ps1 tidak ditemukan, periksa apakah hasil ekstraksi memiliki subfolder lagi. Jika data kurang, gunakan paket lengkap atau revisi Git yang memuat data/contextual. Training dari JSONL tidak memerlukan PDF asli maupun Tesseract.

### 1.3 Instal Python 3.12 dan buat .venv

Gunakan [instalasi Python melalui uv](https://docs.astral.sh/uv/guides/install-python/) agar versi sesuai dengan setup.ps1. Jika terminal sedang menggunakan environment proyek lain, jalankan deactivate terlebih dahulu atau buka terminal baru.

~~~powershell
uv python install 3.12
uv python find 3.12
if (!(Test-Path .\.venv)) { uv venv --python 3.12 }
Test-Path .\.venv\Scripts\Activate.ps1
~~~

Hasil terakhir harus True. Buat environment sendiri di setiap PC. Folder .venv dari komputer lain dapat menyimpan jalur interpreter yang sudah tidak berlaku. Setup juga dapat membuat .venv secara otomatis jika folder belum ada.

### 1.4 Aktifkan virtual environment

~~~powershell
.\.venv\Scripts\Activate.ps1
$env:VIRTUAL_ENV
python --version
python -c "import sys; print(sys.executable); assert sys.prefix != sys.base_prefix"
~~~

Pastikan Python 3.12 dan jalur berakhir dengan HVAC\.venv\Scripts\python.exe, sesuai nama folder proyek. Prompt biasanya menampilkan (.venv). Untuk VS Code, gunakan **Python: Select Interpreter** dan pilih interpreter tersebut. Lihat juga [panduan environment uv](https://docs.astral.sh/uv/pip/environments/).

Jika PowerShell menampilkan pesan *running scripts is disabled*, periksa kebijakan terlebih dahulu. Jika diizinkan di PC tersebut, gunakan RemoteSigned hanya untuk sesi ini lalu ulangi aktivasi.

~~~powershell
Get-ExecutionPolicy -List
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
~~~

Untuk berkas unduhan yang ditandai Windows, tinjau sumber dan isi skrip sebelum membuka blokir melalui Properties pada berkas tepercaya. Pada perangkat organisasi, ikuti kebijakan administrator. Jika hanya perlu menjalankan Python tanpa aktivasi, gunakan jalur langsung seperti .\.venv\Scripts\python.exe --version.

### 1.5 Pasang dependensi dan periksa GPU

Pilih satu jalur setup. Sediakan internet untuk paket Python dan unduhan awal google-bert/bert-base-cased. Setup menjalankan uv sync --frozen --python 3.12 berdasarkan uv.lock, lalu menjalankan pengujian proyek.

**RTX 4050 atau 5060** — Pastikan driver NVIDIA terpasang dan GPU muncul di nvidia-smi. Setup GPU memasang ulang PyTorch dengan backend otomatis dan memeriksa CUDA.

~~~powershell
nvidia-smi
.\setup.ps1
$LASTEXITCODE
~~~

Lanjutkan jika tes berakhir dengan OK dan kode keluar 0. Periksa kembali interpreter dan akses GPU.

~~~powershell
.\.venv\Scripts\Activate.ps1
python -c "import torch; print('PyTorch', torch.__version__, 'CUDA build', torch.version.cuda); print('CUDA aktif', torch.cuda.is_available()); print(torch.cuda.get_device_name(0), 'BF16', torch.cuda.is_bf16_supported()) if torch.cuda.is_available() else print('CPU')"
~~~

Untuk training NVIDIA, CUDA aktif harus True dan nama GPU harus sesuai. Jika BF16 tidak tersedia, model memakai FP32. Hindari menjalankan uv sync atau uv run yang menyinkronkan ulang dependensi setelah setup GPU karena build PyTorch dapat berubah.

**CPU saja** — Untuk menguji kode di PC tanpa CUDA, pilih perintah berikut sebagai pengganti setup GPU. Training penuh di CPU dapat berlangsung lama.

~~~powershell
.\setup.ps1 -Cpu
.\.venv\Scripts\Activate.ps1
.\train.ps1 -Cpu -Check
~~~

### 1.6 Verifikasi sebelum training

~~~powershell
uv pip check
python -m unittest discover -s tests -v
python audit.py
~~~

Pengujian dapat diulang setelah pindah PC atau memperbarui kode. Audit memeriksa data dan menulis ulang label_counts.csv. Untuk dataset lengkap saat ini, cocokkan hasil dengan tabel berikut.

| Kelompok | PDF | Fragmen |
|---|---:|---:|
| Train | 9 | 482.276 |
| Validation | 1 | 12.644 |
| Test | 1 | 37.839 |
| Total | 11 | 532.759 |

Gunakan -Check untuk memeriksa konfigurasi dan fingerprint tanpa menjalankan training. Pilih baris sesuai perangkat. Jika muncul device cpu, pemeriksaan data masih bisa lulus, tetapi GPU belum siap.

~~~powershell
# RTX 4050
.\train.ps1 -Check
# RTX 5060
.\train-rtx5060.ps1 -Check
~~~

### 1.7 Mulai eksperimen pertama

Pilih satu baris sesuai GPU. Contoh ini menjalankan satu epoch pada split 9/1/1. Untuk percobaan lebih kecil, lihat bagian 2. Jika ingin langsung menjalankan training dengan target default (5 epoch untuk RTX 5060 dan 30 untuk train.ps1), gunakan bagian 3 atau profil RTX 5060.

~~~powershell
# RTX 4050 Laptop 6 GB, i5-13450HX, RAM 12 GB
.\train.ps1 -Batch 2 -Accumulate 16 -Epochs 1 -Out runs/trial4050
# RTX 5060
.\train-rtx5060.ps1 -Epochs 1 -Out runs/trial5060
~~~

Saat unduhan awal selesai, laporan pemuatan BERT dapat menampilkan UNEXPECTED untuk bert.pooler dan cls.* karena model memakai head NER sendiri. Periksa pesan lain jika ada traceback atau bobot encoder yang hilang. Pantau GPU dengan nvidia-smi di terminal kedua. Setelah eksperimen selesai, periksa hasil di folder yang diberikan ke -Out.

~~~powershell
# Sesuaikan dengan folder eksperimen yang dijalankan
$run = 'runs/trial4050'
Get-ChildItem $run
Get-Content "$run\history.json" -Raw | ConvertFrom-Json
(Get-Content "$run\test.json" -Raw | ConvertFrom-Json).entity.micro
~~~

### 1.8 Membuka kembali proyek dan menutup sesi

Setiap terminal baru perlu aktivasi ulang jika menggunakan perintah python langsung. Instalasi dependensi tidak perlu diulang setiap sesi.

~~~powershell
Set-Location "$HOME\HVAC"
.\.venv\Scripts\Activate.ps1
python --version
~~~

Gunakan folder baru untuk eksperimen baru atau ikuti bagian 4 untuk resume. Setelah proses selesai atau sudah berhenti dengan aman, keluar dari virtual environment.

~~~powershell
deactivate
~~~

### 1.9 Mengatasi kendala umum

| Gejala | Tindakan |
|---|---|
| uv tidak dikenali | Buka terminal baru, jalankan Get-Command uv dan ulangi pemeriksaan instalasi di 1.1. |
| Python mengarah ke luar proyek | Periksa Get-Location, aktifkan .venv dan periksa sys.executable. |
| ModuleNotFoundError | Jalankan setup yang sesuai di folder proyek lalu periksa uv pip check. |
| CUDA unavailable | Periksa nvidia-smi, driver, torch.version.cuda dan jalankan setup GPU. Intel UHD tidak mendukung CUDA. |
| CUDA out of memory | Tutup aplikasi lain yang memakai GPU. Coba -Batch 1 -Accumulate 32. Lanjutkan dari last.pt bila tersedia. |
| Folder output sudah ada | Pilih nama -Out baru atau gunakan -Resume jika ada last.pt yang cocok. |
| Dataset or split changed | Pulihkan versi data dan split saat checkpoint dibuat, atau mulai eksperimen baru. |
| Unduhan BERT gagal | Periksa akses internet ke Hugging Face. Jika folder run sudah terbentuk tanpa checkpoint, pilih -Out baru. |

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

Target default RTX 5060 adalah 5 epoch total, termasuk epoch sebelum resume. Angka 6144 MiB adalah ambang pemilihan batch awal, bukan batas penggunaan VRAM. Jumlah epoch mengatur durasi training. Untuk mengurangi kebutuhan memori per langkah, gunakan -Batch 2 -Accumulate 16. Jika mengubah target saat resume, jadwal learning rate dihitung kembali berdasarkan target baru.

Ini perkiraan awal. Jika memori tidak cukup, tutup aplikasi lain dan gunakan -Batch 2 atau -Batch 1. Tanpa -Accumulate, batch harus membagi 32. Default profil ini menyimpan last.pt setiap 500 pembaruan optimizer dan setiap akhir epoch. Parameter lain mengikuti bagian 3. Contoh dengan pilihan PDF dan resume setelah jeda pada bagian 4 berikut menggunakan folder eksperimen terpisah.

~~~powershell
$docs = @('3b1bf1.pdf', 'bc7a25.pdf')
.\train-rtx5060.ps1 -Documents $docs -Out runs/pair -Epochs 5
~~~

Setelah berhenti dan menyalin seluruh folder run, ulangi pilihan PDF dan split yang sama di PC berikutnya.

~~~powershell
$docs = @('3b1bf1.pdf', 'bc7a25.pdf')
.\train-rtx5060.ps1 -Resume -Documents $docs -Out runs/pair -Batch 2 -Epochs 5
~~~

## 2. Pilih dokumen

Default split.json membagi 11 PDF berdasarkan dokumen sumber. Sembilan PDF untuk training, satu untuk validasi dan satu untuk test. Hanya baris reviewed=true yang masuk. Kualitas semantik tetap memerlukan validasi manusia.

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
| -Epochs | 30 (train.ps1), 5 (RTX 5060) | Target total epoch, termasuk yang sudah selesai |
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

## 6. Evaluasi mandiri setelah training

Untuk mengevaluasi seluruh data dalam split checkpoint, jalankan satu perintah dari folder proyek.

~~~powershell
.\evaluate.ps1 -Checkpoint runs/rtx5060_batch96/best.pt -Partition all -Batch 32
~~~

Padanannya di Python adalah `python -m hvac.evaluate --checkpoint runs/rtx5060_batch96/best.pt --partition all --batch 32`. Hasil tersimpan di `runs/rtx5060_batch96/evaluation/best-all/`. Gunakan `-Out` dengan folder baru untuk mengulang evaluasi.

- `train/`, `validation/` dan `test/` berisi metrik dan confusion matrix masing-masing split.
- `overall/` merangkum semua split dengan menjumlahkan confusion matrix dan komponen loss berbobot. Data hanya diprediksi sekali.
- `comparison.csv` membandingkan keempat laporan. Gunakan skor test untuk menilai generalisasi karena overall juga mencakup data latih.

Split standar mencakup 11 dokumen. Jika training memakai subset dokumen, evaluasi mengikuti subset dalam sessions.json agar fingerprint sesuai. Tanpa -Partition, perintah tetap mengevaluasi test saja.

Untuk membandingkan train dan validation dengan checkpoint yang sama, jalankan dari folder proyek di PC training.

~~~powershell
.\evaluate.ps1 -Checkpoint runs/rtx5060_batch96/best.pt -Partition train-validation -Batch 32
~~~

Mode train-validation menghasilkan dua subfolder train dan validation dalam runs/rtx5060_batch96/evaluation/best-train-validation serta comparison.csv berisi loss, akurasi token dan F1 entitas micro, macro, weighted. Jika memakai -Out, dua subfolder dan CSV disimpan di lokasi tersebut. Gunakan -Partition train untuk data latih saja. Python mendukung --partition train dan --partition train-validation. Evaluasi memakai split dari sessions.json jika tersedia dan tidak menghitung skor test pada mode train-validation.

Skor train dihitung ulang dalam mode evaluasi tanpa dropout pada checkpoint terpilih. Loss ini bisa berbeda dari rata-rata training loss per epoch di history.json. Grafik epoch tetap berasal dari history.json. Bandingkan selisih F1 train dan validation sebagai salah satu indikator generalisasi.


Jalankan dari folder proyek. Sesuaikan jalur best.pt dengan folder eksperimen. Untuk run default RTX 4050 gunakan runs/baseline/best.pt. Skrip memakai CUDA bila tersedia. Tambahkan -Cpu jika diperlukan.

~~~powershell
.\evaluate.ps1 -Checkpoint runs/rtx5060/best.pt -Partition validation
.\evaluate.ps1 -Checkpoint runs/rtx5060/best.pt -Partition test
~~~

Gunakan validasi untuk memilih konfigurasi. Jalankan test setelah keputusan model final. Training masih menghasilkan test.json seperti sebelumnya. Evaluasi mandiri membaca checkpoint tanpa mengubah bobot, history.json atau test.json. Untuk mengulang, pilih folder keluaran baru dengan -Out runs/report02. Bila memori terbatas gunakan -Batch 1.

Alternatif Python dengan jalur data yang dapat diatur

~~~powershell
.\.venv\Scripts\python.exe -m hvac.evaluate --checkpoint runs/rtx5060/best.pt --input data/contextual --partition test --out runs/report03
~~~

Simpan sessions.json bersama checkpoint agar pemilihan dokumen training tetap sama. Jika tidak tersedia, default memakai split.json. Gunakan -Split untuk menentukan berkas split yang persis sesuai dengan eksperimen. Fingerprint yang berbeda akan menghentikan evaluasi. Checkpoint lama tanpa fingerprint menghasilkan peringatan dan verified=false. Periksa sendiri versi data dan pembagian dokumen tersebut.

Hasil default berada di subfolder evaluation/best-validation atau evaluation/best-test dalam folder eksperimen.

- metrics.json berisi accuracy token termasuk O, loss cross entropy berbobot atas seluruh token valid, metrik tiap kelas, durasi evaluasi dalam detik, puncak memori CUDA yang dialokasikan PyTorch dan informasi split. Bobot loss berasal dari frekuensi token training.
- metrics.csv memuat precision, recall, F1 dan support per label serta micro, macro dan weighted. Micro menggabungkan hitungan, macro merata-ratakan semua kelas termasuk kategori tanpa support dengan skor nol, dan weighted memakai support aktual. Label O dan padding dikecualikan dari agregat.
- token_confusion.csv memuat 15 label BIO termasuk O. Baris merupakan label aktual dan kolom merupakan prediksi.
- entity_confusion.csv membandingkan kategori pada rentang token yang sama persis. NONE pada baris menandai prediksi tambahan, NONE pada kolom menandai entitas yang terlewat. Batas yang berbeda menghasilkan satu kesalahan dari masing-masing jenis. Evaluasi mengikuti potongan maksimal 510 token sebagaimana training.

~~~powershell
$r = Get-Content .\runs\rtx5060\evaluation\best-test\metrics.json -Raw | ConvertFrom-Json
$r.entity.micro
$r.entity.macro
$r.entity.weighted
~~~

### Grafik evaluasi

Setiap evaluasi mandiri membuat PNG di folder yang sama dengan metrics.json. Simpan history.json di samping checkpoint agar grafik setiap epoch ikut dibuat. Hasil test.json saja tidak memuat pasangan label untuk membentuk confusion matrix.

| File | Cara membaca |
|---|---|
| token_confusion.png | 15 label BIO, termasuk O |
| entity_confusion.png | Tujuh kategori dan NONE untuk kesalahan batas atau entitas yang hilang maupun berlebih |
| training_loss.png | Rata-rata loss micro-batch training setiap epoch selesai |
| validation_f1.png | Entity Micro F1 pada validasi setiap epoch, termasuk bila evaluasi dijalankan pada test |

Baris menunjukkan kelas aktual dan kolom menunjukkan prediksi. Angka adalah jumlah kasus, titik berarti nol dan intensitas warna adalah persentase dalam baris aktual. Titik oranye pada kurva menandai epoch pertama dengan loss terendah atau F1 tertinggi. Grafik memakai semua epoch yang tercatat, termasuk sesudah epoch terbaik.

Jika metrics.json dan kedua CSV confusion matrix sudah ada, buat ulang PNG tanpa menjalankan model. Sesuaikan kedua jalur agar berasal dari eksperimen yang sama. Perintah ini menimpa PNG bernama sama.

~~~powershell
.\.venv\Scripts\python.exe -m hvac.visualize --report runs/rtx5060/evaluation/best-test --history runs/rtx5060/history.json
~~~

## Arsitektur dan keluaran

### Character Transformer Encoder (CTE)

CTE membentuk satu vektor untuk setiap token dari karakter penyusunnya. BERT kemudian mengolah urutan vektor tersebut untuk mempelajari hubungan antartoken. Misalnya, token `kW` memiliki susunan karakter yang sama dalam *power input 2 kW* dan *cooling capacity 2 kW*. Konteks yang membantu membedakan `POWER_UNIT` dari `CAPACITY_UNIT` tersedia ketika BERT memproses seluruh potongan teks.

~~~mermaid
flowchart TD
    A["Token R410A"] --> B["Karakter dengan penanda awal: [REP] R 4 1 0 A"]
    B --> C["Embedding karakter + posisi absolut (6 x 128)"]
    C --> D["Dua lapisan Transformer karakter dengan RMSNorm"]
    D --> E["Ambil vektor [REP] (128)"]
    E --> F["Proyeksi linear dari 128 ke 768"]
    F --> G["Susun semua vektor token di antara [CLS] dan [SEP]"]
    G --> H["BERT Base Cased"]
    H --> I["Klasifikasi linear per token (15 kelas BIO)"]
~~~

#### Dari karakter ke vektor token

1. **Tokenisasi.** Fungsi `tokenize` di [hvac/data.py](hvac/data.py) mempertahankan bentuk teknis seperti `R410A` dan `5°C` sebagai token utuh. Kosakata karakter menggabungkan karakter dasar HVAC dengan karakter yang muncul pada data latih.
2. **Pengodean.** Fungsi `collate` di [hvac/model.py](hvac/model.py) menambahkan `[REP]` di awal setiap token dan mengambil maksimal 64 karakter pertama. Karakter di luar kosakata memakai `[UNK]`. Posisi `[PAD]` menyamakan panjang masukan dalam satu batch dan diabaikan oleh mekanisme perhatian.
3. **Embedding.** `CharacterEncoder` menjumlahkan vektor karakter dengan vektor posisi absolut yang dipelajari. Tersedia 65 posisi, termasuk posisi awal untuk `[REP]`. Sebelum padding, `R410A` menghasilkan enam vektor berdimensi 128.
4. **Representasi token.** Setelah dua lapisan Transformer, keluaran pada posisi `[REP]` merangkum karakter dalam token. Lapisan linear memproyeksikan vektor ini dari 128 ke 768 dimensi sesuai ukuran masukan BERT Base.

#### Struktur setiap lapisan CTE

Kelas `RMSCharacterLayer` menerapkan dua blok residual. Setiap blok menggunakan RMSNorm setelah penjumlahan residual (*post-norm*).

| Tahap | Operasi |
|---|---|
| Self-attention | Empat head, masing-masing 32 dimensi, mempelajari hubungan antarkarakter dalam satu token |
| Residual pertama | Jumlahkan masukan dengan keluaran attention setelah dropout, lalu terapkan RMSNorm |
| Feed-forward | Proyeksi 128 → 512, aktivasi GELU, dropout, lalu proyeksi 512 → 128 |
| Residual kedua | Jumlahkan hasil blok pertama dengan keluaran feed-forward setelah dropout, lalu terapkan RMSNorm |

Dropout menggunakan probabilitas 0,1. RMSNorm membagi vektor dengan akar rata-rata kuadrat komponennya yang ditambah epsilon `1e-6`, lalu mengalikan hasilnya dengan skala yang dipelajari per dimensi. Dua lapisan CTE memiliki total empat RMSNorm. BERT tetap menggunakan LayerNorm bawaan model pralatih.

#### Integrasi dengan BERT dan keluaran BIO

`HVACModel.forward` menyusun kembali vektor token sesuai urutan teks dan menambahkan embedding `[CLS]` dan `[SEP]` dari BERT. Setiap potongan memuat maksimal 510 token teks sehingga totalnya tidak melebihi 512 posisi. Vektor CTE masuk langsung melalui `inputs_embeds`, tanpa pemecahan ulang menjadi subtoken WordPiece.

Untuk setiap token teks, klasifikator linear menghasilkan 15 skor, yaitu `O` serta pasangan `B-` dan `I-` untuk tujuh kategori entitas. Saat prediksi, softmax mengubah skor menjadi probabilitas dan argmax memilih label. Fungsi `entities` memperlakukan `I-` tanpa pendahulu yang sesuai sebagai awal entitas baru.

### Training dan evaluasi

AdamW memakai LR 1e-4 untuk CTE dan head serta 2e-5 untuk BERT. Bobot loss adalah invers akar frekuensi kelas training. Warmup 10%, cosine decay, clipping 1, seed 42, BF16 jika didukung dan FP32 untuk perangkat lainnya. Default batch 2 dengan akumulasi 16 langkah, target 30 epoch pada train.ps1 atau 5 epoch pada profil RTX 5060 dan patience 5 berdasarkan micro F1 entitas validasi.

runs/baseline memuat best.pt, history.json dan test.json. Evaluasi melaporkan precision, recall, F1 dan support per kelas serta micro tanpa O. Accuracy token mencakup O. Pencocokan entitas mensyaratkan batas dan kategori sama.

## Prediksi JSONL test

Gunakan perintah berikut untuk memprediksi data test tanpa PDF atau OCR.

```powershell
.\.venv\Scripts\python.exe -m hvac predict --test --run runs/rtx5060_batch96 --batch 16
```

Perintah membaca best.pt dan split sesi terakhir di sessions.json. Jika sessions.json tidak ada, program membaca split.json di root proyek. Hanya fragmen reviewed=true dari data/contextual yang diproses. Gunakan --data untuk memilih folder JSONL lain atau --checkpoint sebagai pengganti --run untuk memilih file model.

Hasil entities.csv dan predictions.jsonl disimpan di prediction/test_jsonl dalam folder checkpoint. Untuk mengulang prediksi, pilih folder baru dengan --out agar hasil lama tetap utuh.

### Visualisasi kalimat dan hasil prediksi

Perintah `predict --test` juga membuat `samples.html`. Buka file ini di browser untuk mencari teks atau ID, memilih kategori dan membandingkan hasil prediksi dengan anotasi acuan. Kolom kiri berisi fragmen yang seluruh entitasnya cocok, termasuk fragmen tanpa entitas. Kolom kanan menampilkan token yang berbeda, prediksi BIO yang direkonstruksi dari batas entitas, dan label BIO acuan pada posisi yang sama. O berarti di luar entitas. Hijau berarti kategori serta batas token cocok. Jingga menandai prediksi tanpa pasangan tepat, sedangkan ungu menandai entitas acuan yang tidak cocok. Confidence merupakan rata-rata probabilitas token prediksi dalam entitas.

Untuk membuat ulang visualisasi dari hasil yang sudah ada tanpa menjalankan model, gunakan perintah berikut.

~~~powershell
.\.venv\Scripts\python.exe -m hvac.samples --input runs/rtx5060_batch96/prediction/test_jsonl/predictions.jsonl
~~~

File HTML menyimpan semua teks dan anotasi test secara lokal. Gunakan `--out` untuk menentukan lokasi file HTML lain.

## Prediksi PDF

Gunakan PDF yang tersedia di PC dan checkpoint terbaik dari run yang selesai. Untuk contoh bagian 1.7, ganti runs/baseline/best.pt dengan runs/trial4050/best.pt atau runs/trial5060/best.pt. Pilih folder keluaran baru. Untuk PDF pindai ikuti bagian OCR di bawah.

```powershell
.\.venv\Scripts\python.exe -m hvac predict --input "C:\manual.pdf" --checkpoint runs/baseline/best.pt --out runs/manual
```

Hasil berupa entities.csv, summary.json dan highlighted.pdf. Offset start inklusif dan end eksklusif terhadap text. Sorotan memakai kotak kata PDF atau OCR sehingga tanda baca yang menempel bisa ikut tersorot. Confidence adalah rata-rata probabilitas token.

## Ekstraksi ulang opsional

Di komputer asal PDF berada di data/raw. Untuk PDF pindai pasang Tesseract dengan bahasa eng. Jika di luar PATH, atur $env:TESSERACT_CMD ke lokasi tesseract.exe. Mode auto memakai OCR pada halaman bergambar tanpa teks. Halaman dengan lapisan teks rusak mungkin memerlukan --mode ocr. OCR memakai 300 dpi, grayscale, bicubic 1,5 kali dan CLAHE. Untuk mengekstrak ulang jalankan .\prepare.ps1 -Extraction data/new_extracted. Perintah ini hanya menghasilkan teks dan koordinat. Anotasi dilakukan terpisah setelah membaca konteks.

Catatan validasi 25ae1b.pdf (test). Pada halaman 239–248, judul satuan bersama `unit : kW` mencakup kapasitas dan konsumsi daya. Anotasi mempertahankan POWER_UNIT untuk 10 fragmen tersebut. Tinjau sebelum evaluasi karena BIO hanya menyimpan satu kategori per token.
