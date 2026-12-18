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

Model memproses teks pada dua tingkat. CTE mempelajari susunan karakter dalam satu token. Backbone BERT menggabungkan informasi antartoken sebelum klasifikator menentukan label BIO untuk setiap token teks.

~~~mermaid
flowchart TD
    A["Teks HVAC"] --> B["Tokenisasi dan pemotongan hingga 510 token"]
    subgraph CTE["CTE per token"]
        C["Contoh R410A → [REP] R 4 1 0 A"] --> D["Embedding karakter + posisi absolut (6 × 128)"]
        D --> E["2 lapisan Transformer karakter dengan RMSNorm"]
        E --> F["Vektor [REP] → proyeksi linear 128 → 768"]
    end
    B --> C
    F --> G["Susun [CLS], vektor token, [SEP] dan attention mask"]
    subgraph BERT["Backbone BERT Base Cased"]
        H["Tambah embedding posisi dan segmen → LayerNorm → dropout"]
        subgraph ENC["Blok encoder × 12"]
            I["Self-attention dua arah, 12 head × 64 dimensi"]
            I --> J["Proyeksi → dropout → residual + LayerNorm"]
            J --> K["Feed-forward 768 → 3072 → GELU → 768"]
            K --> L["Dropout → residual + LayerNorm"]
        end
        H --> I
        L --> M["last_hidden_state, 768 dimensi per posisi"]
    end
    G --> H
    M --> N["Klasifikator linear 768 → 15 skor per token"]
    N --> O["Pelatihan: cross-entropy berbobot dengan label acuan"]
    N --> P["Prediksi: softmax → argmax → label BIO"]
    P --> Q["Gabungkan token menjadi entitas dan hitung confidence"]
    Q --> R["Teks entitas, kategori, posisi dan confidence"]
~~~

### Character Transformer Encoder (CTE)

CTE membentuk satu vektor untuk setiap token dari karakter penyusunnya. BERT kemudian mengolah urutan vektor tersebut untuk mempelajari hubungan antartoken. Misalnya, token `kW` memiliki susunan karakter yang sama dalam *power input 2 kW* dan *cooling capacity 2 kW*. Konteks yang membantu membedakan `POWER_UNIT` dari `CAPACITY_UNIT` tersedia ketika BERT memproses seluruh potongan teks.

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

### Backbone BERT Base Cased

[HVACModel.forward](hvac/model.py) menggunakan `google-bert/bert-base-cased` tanpa *pooler*. Model mempertahankan representasi setiap posisi agar dapat membedakan beberapa entitas dalam satu kalimat.

1. **Masukan BERT.** Vektor hasil proyeksi CTE masuk melalui `inputs_embeds` tanpa tokenisasi ulang WordPiece. Embedding `[CLS]` dan `[SEP]` berasal dari tabel embedding BERT. Keduanya mengapit maksimal 510 token teks sehingga panjang masukan tidak melebihi 512 posisi. `attention_mask` menandai posisi yang valid, termasuk kedua token khusus.
2. **Posisi dan segmen.** BERT menambahkan embedding posisi token dan embedding segmen 0, kemudian menerapkan LayerNorm dan dropout. Posisi di CTE menunjukkan urutan karakter dalam kata, sedangkan posisi di BERT menunjukkan urutan token dalam potongan teks.
3. **Konteks dua arah.** Pada setiap lapisan, 12 *attention head* membentuk query, key, dan value berdimensi 64 per head. Setiap token dapat memperhatikan token di kiri dan kanannya. Hasil semua head digabungkan dan diproyeksikan kembali ke 768 dimensi.
4. **Transformasi per posisi.** Jaringan *feed-forward* memperluas vektor dari 768 ke 3.072 dimensi, menerapkan GELU, lalu memproyeksikannya kembali ke 768 dimensi. Blok attention dan feed-forward masing-masing diikuti dropout, penjumlahan residual, dan LayerNorm. Konfigurasi BERT menggunakan dropout 0,1.

### Dari representasi kontekstual ke label BIO

Untuk ukuran batch `B` dan panjang teks terpanjang dalam batch `T`, bentuk tensor berubah sebagai berikut.

| Tahap | Bentuk tensor | Isi |
|---|---|---|
| Proyeksi CTE | `N × 768` | Satu vektor per token valid dari seluruh batch, dengan `N` jumlah token valid |
| Masukan BERT | `B × (T + 2) × 768` | Urutan token beserta posisi khusus dan padding |
| Keluaran lapisan ke-12 | `B × (T + 2) × 768` | Representasi kontekstual pada setiap posisi |
| Klasifikator linear | `B × T × 15` | Skor mentah (*logits*) untuk `O` serta pasangan `B-` dan `I-` dari tujuh kategori |

Klasifikator menerima `last_hidden_state[:, 1:-1]`. Untuk urutan yang lebih pendek, posisi setelah token teks terakhir diabaikan melalui target `-100` saat pelatihan dan pemotongan sesuai panjang asli saat prediksi.

- **Pelatihan.** [hvac/train.py](hvac/train.py) menghitung *cross-entropy* langsung dari logits. Bobot setiap kelas adalah kebalikan akar frekuensi label pada data latih, dengan frekuensi minimum satu. Label `O` ikut dihitung.
- **Prediksi.** [hvac/predict.py](hvac/predict.py) menggunakan softmax dan memilih kelas dengan probabilitas tertinggi untuk setiap token. Fungsi [entities](hvac/data.py) menggabungkan label BIO yang berurutan. Jika `I-` muncul tanpa pendahulu yang sesuai, fungsi memulai entitas baru.

### Contoh keluaran model

Pada cuplikan *on the outdoor unit.* dari [contoh prediksi](#contoh-prediksi), urutan BIO yang mewakili hasil ekstraksi adalah sebagai berikut.

| Token | on | the | outdoor | unit | . |
|---|---|---|---|---|---|
| Label BIO | `O` | `O` | `B-COMPONENT` | `I-COMPONENT` | `O` |

Dua token membentuk satu entitas **outdoor unit** dengan kategori `COMPONENT` dan confidence **96,1%**. Nilai ini merupakan rata-rata probabilitas label terpilih untuk kedua token. Hasil ekstraksi juga menyimpan posisi karakter `start` (inklusif) dan `end` (eksklusif) terhadap teks asli.

Kedua mode prediksi menghasilkan `entities.csv`. Mode PDF menambahkan `highlighted.pdf` dan `summary.json`. Mode data uji menyimpan anotasi acuan dan entitas prediksi dalam `predictions.jsonl` serta menampilkan perbandingannya di `samples.html`. Langkah menjalankan kedua mode tersedia di [panduan penggunaan](INSTALL.md#prediksi-jsonl-test).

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
