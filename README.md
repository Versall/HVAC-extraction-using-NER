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

~~~mermaid
flowchart TD
    A["Teks dokumen HVAC"] --> B["Tokenisasi"]
    B --> C["CTE · Karakter dalam setiap token"]
    C --> D["BERT · Konteks antartoken"]
    D --> E["Klasifikasi BIO per token"]
    E --> F["Entitas, kategori, posisi, dan confidence"]
~~~

1. **CTE mengenali pola karakter.** Dua lapisan Transformer dengan RMSNorm mengolah karakter dalam setiap token, misalnya `R`, `4`, `1`, `0`, dan `A` pada `R410A`. Hasilnya diproyeksikan dari 128 ke 768 dimensi agar sesuai dengan masukan BERT.
2. **BERT membaca konteks.** Dua belas lapisan BERT Base Cased mengolah hubungan antartoken. Misalnya, kata *power input* dan *cooling capacity* membantu model membedakan makna satuan `kW`.
3. **Klasifikator menentukan entitas.** Untuk setiap token, model memilih satu dari 15 label BIO. `B-` menandai awal entitas, `I-` menandai lanjutannya, dan `O` menandai token di luar entitas.

Pada [contoh prediksi](#contoh-prediksi), `outdoor` dan `unit` membentuk satu entitas **outdoor unit** berkategori `COMPONENT`. Nilai *confidence* **96,1%** merupakan rata-rata probabilitas label kedua token.

| Token | on | the | outdoor | unit | . |
|---|---|---|---|---|---|
| Label | `O` | `O` | `B-COMPONENT` | `I-COMPONENT` | `O` |

[Implementasi model](hvac/model.py) · [Panduan prediksi](INSTALL.md#prediksi-jsonl-test)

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

## Ucapan Terima Kasih

Saya selaku penulis ke-tiga mengucapkan terima kasih kepada **Kak Fahmi** atas bantuan *compute source* untuk pengerjaan proyek ini.

## Kontak penulis

| Penulis | Email institusi |
|---|---|
| Mauliansyah Zulian | <mauliansyah.zulian.393158-2023@ftmm.unair.ac.id> |
| Aulia Primaswara | <aulia.primaswara-2023@ftmm.unair.ac.id> |
| Ahmad Maula Robby | <ahmad.maula.robby-2023@ftmm.unair.ac.id> |
