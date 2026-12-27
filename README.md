---
title: NER Tanaman Herbal
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
---

# Named Entity Recognition pada Teks Tanaman Herbal

Proyek ini merupakan aplikasi berbasis web untuk mengidentifikasi dan mengelompokkan entitas penting dalam abstrak jurnal tanaman herbal berbahasa Indonesia. Sistem menerapkan **Named Entity Recognition (NER)** dengan skema **BIO tagging** untuk mengubah informasi yang terdapat dalam teks menjadi data yang lebih terstruktur.

Aplikasi menerima judul jurnal, nama penulis, tahun terbit, dan abstrak sebagai masukan. Hasil analisis disajikan dalam bentuk penanda berwarna pada teks, ringkasan berdasarkan kategori, serta tabel yang memuat setiap entitas yang terdeteksi.

## Cakupan Entitas

Sistem dirancang untuk mengenali delapan kategori entitas berikut:

| Label        | Kategori                         |
| ------------ | -------------------------------- |
| `HERB`       | Tanaman herbal                   |
| `BODY_PART`  | Bagian atau anggota tubuh        |
| `DISEASE`    | Penyakit atau keluhan            |
| `COMPOUND`   | Senyawa atau kandungan aktif     |
| `EFFECT`     | Efek atau aktivitas biologis     |
| `TREATMENT`  | Terapi atau bentuk pengobatan    |
| `METHOD`     | Metode penelitian atau pengujian |
| `POPULATION` | Populasi atau subjek penelitian  |

## Model yang Digunakan

Penelitian ini menggunakan dua model sebagai bahan perbandingan:

- **Bidirectional Long Short-Term Memory (BiLSTM)** sebagai model utama. Model ini mempelajari konteks suatu token berdasarkan urutan kata sebelum dan sesudahnya.
- **Multinomial Naive Bayes (MNB)** sebagai model baseline. Model ini mengklasifikasikan token berdasarkan fitur yang telah dipelajari tanpa mempertimbangkan hubungan sekuensial secara langsung.

### Hasil Evaluasi

| Model | Precision mikro | Recall mikro | F1 mikro |
| ----- | --------------: | -----------: | -------: |
| BiLSTM | 92,86% | 91,00% | 91,92% |
| MNB | 67,47% | 72,60% | 69,94% |

Tabel 4.12 pada Bab IV melaporkan evaluasi tingkat entitas pada 216 kalimat uji internal dengan 500 entitas acuan. Website menampilkan F1 mikro dari eksperimen ini sebagai informasi model.


## Komponen Proyek

```text
Ner-Skripsi/
├── app.py
├── models/
│   ├── bilstm_ner_model.keras
│   ├── multinb_ner_model.pkl
│   └── ner_mappings.pkl
├── templates/
│   ├── about.html
│   ├── analyze.html
│   ├── evaluate.html
│   └── index.html
├── static/
│   ├── css/
│   │   ├── home.css
│   │   ├── about.css
│   │   └── analyze.css
│   └── images/
├── requirements.txt
├── Dockerfile
└── README.md
```

Komponen utama dalam proyek ini meliputi:

- `app.py` untuk menjalankan aplikasi, memuat model secara lazy, dan menangani proses prediksi.
- `models/` untuk menyimpan model BiLSTM dalam format `.keras`, model Multinomial Naive Bayes, dan konfigurasi pemetaan NER.
- `templates/` dan `static/` untuk membentuk antarmuka web serta menyediakan aset pendukung.
- `requirements.txt` dan `Dockerfile` untuk mendefinisikan lingkungan aplikasi.

## Teknologi

Aplikasi dikembangkan menggunakan Python, Flask, TensorFlow/Keras, Scikit-learn, NumPy, HTML, dan CSS.

Model BiLSTM dimuat dari arsitektur dan bobot yang tersimpan di `models/bilstm_ner_model.keras`. Pemuat model menyediakan layer `StripMask` dan melewati konfigurasi training yang tidak diperlukan untuk prediksi. Untuk Keras 3.12 pada Python 3.10, konfigurasi `quantization_config: null` dari ekspor Keras 3.13 disesuaikan hanya di memori. File model asli tidak ditulis ulang. Simpan `ner_mappings.pkl` dari ekspor pelatihan yang sama agar pemetaan token dan label sesuai.

Model Multinomial Naive Bayes dimuat dari `models/multinb_ner_model.pkl`, berupa dictionary berisi `model` (MultinomialNB) dan `vectorizer` (DictVectorizer). Fitur token dan konteks mengikuti nama fitur vectorizer tersebut. Referensi helper notebook yang tersimpan sebagai metadata tidak diperlukan saat inferensi web. Ekspor lama berupa Pipeline di `naive_bayes_ner_model.pkl` tetap didukung jika file model baru tidak tersedia.

Multinomial Naive Bayes memilih kelas dengan probabilitas tertinggi; penyaringan tambahan hanya diterapkan jika `best_nb_threshold` tersedia pada mapping ekspor. BiLSTM tetap menggunakan `best_threshold` dari ekspor pelatihannya. Probabilitas digunakan secara internal untuk prediksi, tidak disertakan dalam hasil. Perbaikan urutan BIO dilakukan setelah seluruh potongan BiLSTM digabung. Abstrak di atas 1.000 token ditolak dengan pesan validasi agar bagian akhir tidak terpotong diam-diam.

Pengujian aplikasi memeriksa pemuatan model, alur prediksi, dan tampilan; pengujian ini tidak mengukur ulang akurasi penelitian. Untuk menilai kesalahan label dan kesesuaian tokenisasi secara menyeluruh, diperlukan kode preprocessing/pelatihan serta data uji beranotasi dari ekspor model yang sama.

### Aturan konteks dan penyajian entitas

- Sesuai aturan anotasi yang diminta, `ekstrak` yang langsung diikuti entitas HERB digabung sebagai satu TREATMENT, misalnya `ekstrak lengkuas putih` dan `ekstrak kunyit`. Bagian tanaman seperti `daun` atau `rimpang` di antaranya ikut dalam frasa. Salah ketik `esktrak` pada contoh input juga dikenali hanya dalam konteks ini; ejaan asli tetap ditampilkan. Nama tanaman yang disebut sendiri tetap mengikuti label model.
- Aturan tersebut diterapkan setelah prediksi kedua model. Ini bukan pelatihan ulang dan bukan bukti peningkatan akurasi. Nilai F1 penelitian yang tercantum merupakan evaluasi model sebelumnya, bukan evaluasi baru atas aturan ini. Evaluasi akhir memerlukan data beranotasi dengan aturan frasa yang sama.
- Detail Entitas Unik menggabungkan kata atau frasa yang hanya berbeda kapitalisasi dalam satu baris, dengan semua label yang ditemukan. Ringkasan kategori mencantumkan frasa sekali di setiap kategori yang terdeteksi. Abstrak menampilkan ejaan dan label masing-masing kemunculan. Untuk frasa TREATMENT, ejaan `ekstrak` diutamakan jika ditemukan bersama varian `esktrak`.
- Sorotan memakai posisi token pada input asli sehingga penulisan angka, spasi, tanda baca, dan ejaan tidak direkonstruksi dari token model.
- Angka desimal seperti `7,88` dan `0.05` menjadi satu token, mengikuti bentuk angka desimal yang ditemukan pada kosakata kedua artefak model. Aturan tokenisasi lain tetap perlu dibandingkan dengan notebook pelatihan aslinya.
- Rangkaian panjang tanpa huruf yang didominasi simbol seperti `#!$&` ditolak sebagai indikasi teks salinan rusak. Pemeriksaan ini bersifat heuristik, bukan koreksi OCR; teks asli tetap ada di formulir untuk diperbaiki. Angka, persentase, satuan, dan notasi statistik biasa tetap diperbolehkan. Bagian yang rusak harus disalin ulang dari sumber atau ditranskripsi dengan OCR dan diperiksa, bukan ditebak oleh aplikasi.

## Menjalankan secara lokal

Pada Windows PowerShell, gunakan virtual environment proyek:

```powershell
.\venv\Scripts\python.exe app.py
```

Buka `http://127.0.0.1:5000`. Untuk memeriksa halaman dan prediksi kedua model:

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

Untuk menelusuri prediksi per token dan cakupan kosakata:

```powershell
.\venv\Scripts\python.exe scripts/diagnose_ner.py tests/fixtures/temulawak_screenshot.txt --output diagnostics/temulawak_audit.json
```

Fixture temulawak ditranskripsikan dari gambar pengguna untuk mereproduksi masalah; fixture ini bukan data uji beranotasi. Audit menampilkan tag aplikasi dan frekuensi label fitur token yang tersimpan pada model NB, tanpa menghitung akurasi. Istilah yang tidak ditemukan pada kosakata tetap dapat diprediksi dari konteks, tetapi tidak ada jaminan labelnya benar. Model yang berhasil dimuat dan pengujian program yang lulus tidak membuktikan bahwa seluruh hasil NER sudah tepat.

## Konfigurasi VPS

Konfigurasi Docker menggunakan satu worker Gunicorn agar hanya ada satu salinan model di RAM. Dua thread tetap memungkinkan aplikasi menangani lebih dari satu koneksi tanpa menggandakan proses TensorFlow. Model BiLSTM dan Multinomial Naive Bayes baru dimuat ketika dipilih untuk analisis.

Nilai berikut dapat disesuaikan ketika container dijalankan:

| Environment variable   | Default | Keterangan                                            |
| ---------------------- | ------: | ----------------------------------------------------- |
| `WEB_WORKERS`          |     `1` | Pertahankan satu worker pada VPS dengan RAM terbatas. |
| `WEB_THREADS`          |     `2` | Jumlah thread permintaan pada worker.                 |
| `WEB_TIMEOUT`          |   `180` | Batas waktu prediksi dalam detik.                     |
| `STATIC_CACHE_SECONDS` | `86400` | Durasi cache CSS dan gambar di browser.               |
| `PORT`                 |  `7860` | Port aplikasi di dalam container.                     |

Contoh menjalankan container pada VPS:

```bash
docker run -d --restart unless-stopped \
  --name ner-herbal \
  --memory 2g \
  --cpus 2 \
  -p 7860:7860 \
  ner-herbal
```

## Ruang Lingkup Penelitian

Data penelitian berfokus pada sepuluh tanaman herbal, yaitu temulawak, jahe, kunyit, mengkudu, lengkuas, sambiloto, daun sirih, pegagan, kelor, dan kumis kucing.

Proyek ini dikembangkan untuk keperluan akademik dan masih bersifat eksperimental. Hasil prediksi dapat digunakan sebagai pendukung analisis awal, tetapi tidak dimaksudkan untuk menggantikan anotasi manual, penilaian ahli, atau pertimbangan medis.

## Demo

https://named-entity-recognition-toga.web.id/

## Pengembang

**Reza Alfiansyah** — Program Studi Informatika, Universitas Gunadarma
