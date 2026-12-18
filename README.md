# Implementasi Penggunaan Natural Language Processing dalam Ekstraksi Informasi pada Dokumen Sistem HVAC

**Mauliansyah Zulian · Aulia Primaswara · Ahmad Maula Robby**

Teknik Robotika dan Kecerdasan Buatan, Departemen Teknik<br>
Fakultas Teknologi Maju dan Multidisiplin, Universitas Airlangga

**[Panduan instalasi dan penggunaan](INSTALL.md)** · [Contoh prediksi](#contoh-prediksi) · [Arsitektur](#arsitektur-dan-keluaran) · [Hasil evaluasi](#hasil-evaluasi)

## Tentang penelitian

Penelitian ini menggunakan *Named Entity Recognition* (NER) untuk menemukan istilah teknis dalam manual sistem *Heating, Ventilation, and Air Conditioning* (HVAC). Model menggabungkan *Character Transformer Encoder* (CTE) dan BERT untuk mengenali nama komponen, jenis refrigeran, serta satuan tekanan, temperatur, daya, energi, dan kapasitas.

Sistem menerima dokumen PDF atau data uji berformat JSONL. Untuk PDF, sistem menghasilkan daftar entitas dan salinan dokumen dengan sorotan pada teks sumber. Untuk data uji, visualisasi interaktif membandingkan prediksi model dengan anotasi acuan per kalimat.

## Contoh prediksi

![Perbandingan prediksi model dengan anotasi acuan pada kalimat tentang suhu udara luar, duct, dan chamber](docs/images/contoh-prediksi-hvac.png)

*Hijau* menandai kecocokan kategori dan batas entitas. *Jingga* menunjukkan prediksi yang tidak cocok, sedangkan *ungu* menunjukkan entitas acuan yang terlewat atau memiliki batas berbeda. Persentase menunjukkan rata-rata probabilitas token dalam entitas prediksi.

Model mengenali `5°C` sebagai `TEMPERATURE_UNIT` dan `outdoor unit` sebagai `COMPONENT`. Pada frasa *outdoor air temperature*, model juga menandai *outdoor* dan *air* sebagai komponen, padahal keduanya berlabel `O` dalam anotasi acuan. Model menggabungkan *duct and chamber* menjadi satu komponen, sementara anotasi memisahkan *duct* dan *chamber*. Contoh ini memperlihatkan mengapa batas frasa ikut menentukan kebenaran prediksi.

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

## Hasil evaluasi

Sebelas dokumen dibagi berdasarkan dokumen sumber. Sembilan dokumen digunakan untuk pelatihan, satu untuk validasi, dan satu untuk pengujian. Evaluasi tingkat entitas mensyaratkan kategori serta batas awal dan akhir yang sama dengan anotasi acuan.

| Data | Dokumen | Fragmen | Micro-F1 entitas | Macro-F1 entitas |
|---|---:|---:|---:|---:|
| Latih | 9 | 482.276 | 88,04% | 93,31% |
| Validasi | 1 | 12.644 | 87,88% | 97,40% |
| **Uji** | **1** | **37.839** | **77,50%** | **90,24%** |
| Gabungan | 11 | 532.759 | 86,99% | 93,05% |

[Sumber hasil evaluasi](runs/rtx5060_batch96/evaluation/best-all/comparison.csv) · [Metrik per kategori pada data uji](runs/rtx5060_batch96/evaluation/best-all/test/metrics.csv)

Skor uji menunjukkan kinerja pada satu dokumen yang tidak digunakan untuk pelatihan. Skor gabungan juga mencakup data latih sehingga tidak dapat digunakan sebagai ukuran generalisasi ke dokumen lain.

## Kontak penulis

| Penulis | Email institusi |
|---|---|
| Mauliansyah Zulian | <mauliansyah.zulian.393158-2023@ftmm.unair.ac.id> |
| Aulia Primaswara | <aulia.primaswara-2023@ftmm.unair.ac.id> |
| Ahmad Maula Robby | <ahmad.maula.robby-2023@ftmm.unair.ac.id> |
