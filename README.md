---
title: NER Tanaman Herbal
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
---

# NER untuk abstrak penelitian tanaman herbal

Dalam skripsi ini, saya membandingkan cara **BiLSTM** dan **Multinomial Naive Bayes (MNB)** mengenali istilah dalam abstrak ilmiah berbahasa Indonesia. Tugas ini disebut *Named Entity Recognition* (NER). Aplikasi menyoroti nama tanaman, senyawa, metode pengujian, dan istilah lain langsung pada teks asli.

[Menjalankan aplikasi](#menjalankan-aplikasi) · [Hasil penelitian](#model-dan-hasil-penelitian) · [Struktur proyek](#struktur-proyek)

## Mencoba kedua model

[Jalankan aplikasi di komputer sendiri](#menjalankan-aplikasi) atau buka [demo daring](https://named-entity-recognition-toga.web.id/). Dari beranda, pilih **Mulai Analisis**. Keempat kolom wajib diisi. Hanya teks abstrak yang diproses oleh model.

Gunakan contoh fiktif berikut untuk mencoba kedua model dengan teks yang sama.

| Kolom | Contoh isian |
| --- | --- |
| Judul Jurnal | Uji Aktivitas Antioksidan Ekstrak Daun Kelor |
| Nama Penulis | Ayu Lestari |
| Tahun Terbit | 2025 |
| Abstrak | Penelitian ini menguji aktivitas antioksidan ekstrak daun kelor. |

Pilih **BiLSTM**, lalu klik **Proses Analisis NER**. Catat hasilnya, ganti model ke **Multinomial Naive Bayes (MNB)**, lalu klik tombol yang sama.

### Contoh hasil analisis

| Model | Efek (`EFFECT`) | Terapi (`TREATMENT`) |
| --- | --- | --- |
| BiLSTM | aktivitas antioksidan | ekstrak daun kelor |
| MNB | aktivitas antioksidan | ekstrak daun |

Kedua model menandai *aktivitas antioksidan* sebagai efek. Perbedaannya ada pada kata *kelor*. BiLSTM menyertakannya dalam frasa *ekstrak daun kelor*, sedangkan sorotan MNB berhenti di kata *daun*.

Untuk mencoba abstrak lain, gunakan teks dengan panjang maksimal **10.000 karakter dan 1.000 token**. Tanda baca ikut dihitung sebagai token. Jika hasil salinan dari PDF memuat deretan simbol yang sulit dibaca, cocokkan bagian itu dengan dokumen aslinya.

## Membaca hasil

Periksa sorotan pada abstrak untuk melihat letak setiap entitas dalam kalimat. **Tabel Klasifikasi** merangkum temuan per kategori. **Detail Entitas Unik** menggabungkan penulisan seperti *Jahe* dan *jahe* dalam satu baris beserta semua label yang ditemukan.

| Label | Kategori | Contoh |
| --- | --- | --- |
| `HERB` | Tanaman herbal | jahe |
| `BODY_PART` | Bagian tubuh | lambung |
| `DISEASE` | Penyakit atau keluhan | mual |
| `COMPOUND` | Senyawa | gingerol |
| `EFFECT` | Efek atau aktivitas biologis | aktivitas antioksidan |
| `TREATMENT` | Terapi atau bahan perlakuan | ekstrak kunyit |
| `METHOD` | Metode penelitian atau pengujian | DPPH |
| `POPULATION` | Subjek penelitian | ibu hamil |

Ada aturan khusus untuk kata *ekstrak*. Jika model mengenali *kunyit* sebagai tanaman (`HERB`) dalam frasa *ekstrak kunyit*, aplikasi menggabungkan kedua kata itu menjadi satu entitas `TREATMENT`. Aturan ini juga berlaku jika ada bagian tanaman di antaranya, seperti pada *ekstrak rimpang kunyit*. Aplikasi menerapkan aturan ini setelah model yang dipilih selesai membuat prediksi.

## Model dan hasil penelitian

Penelitian ini berfokus pada sepuluh tanaman obat keluarga (TOGA), yaitu jahe, kunyit, temulawak, lengkuas, daun sirih, kelor, pegagan, sambiloto, mengkudu, dan kumis kucing.

Kedua model dilatih dengan data yang sama. Setiap token diberi label secara manual dengan skema BIO. Misalnya, pada frasa *aktivitas antioksidan*, `aktivitas` mendapat label `B-EFFECT` sebagai awal entitas dan `antioksidan` mendapat label `I-EFFECT` sebagai kelanjutannya. Token di luar entitas diberi label `O`.

- **Bidirectional Long Short-Term Memory (BiLSTM)** membaca urutan token dari dua arah untuk memahami konteks sebelum dan sesudah setiap token.
- **Multinomial Naive Bayes (MNB)** menggunakan ciri setiap token, termasuk kata yang muncul tepat sebelum dan sesudahnya.

Tabel 4.12 pada Bab IV skripsi merangkum hasil evaluasi pada **216 kalimat uji internal** dengan **500 entitas acuan**. Ketiga metrik dihitung pada tingkat entitas.

| Model | Presisi mikro | Recall mikro | F1 mikro |
| --- | ---: | ---: | ---: |
| BiLSTM | 92,86% | 91,00% | 91,92% |
| MNB | 67,47% | 72,60% | 69,94% |

Skor F1 di halaman analisis berasal dari data uji tersebut. Angka ini tidak menunjukkan tingkat keyakinan model terhadap abstrak yang baru dimasukkan. Evaluasi dilakukan sebelum penambahan aturan untuk frasa seperti *ekstrak kunyit*.

Repositori ini menyediakan aplikasi dan model terlatih. Untuk menghitung ulang hasil penelitian, diperlukan notebook pelatihan dan data uji beranotasi yang tidak disertakan di sini.

Hasil NER tetap perlu diperiksa dalam konteks artikel aslinya. Aplikasi tidak menilai khasiat tanaman atau memberikan saran medis.

## Menjalankan aplikasi

Aplikasi ini menggunakan Flask, TensorFlow/Keras untuk BiLSTM, dan scikit-learn untuk MNB. Model terlatih sudah tersedia di [folder `models/`](models/). Aplikasi memuat setiap model saat pertama kali dipakai, jadi analisis pertama bisa memakan waktu lebih lama.

Salin repositori, lalu pilih salah satu cara di bawah ini.

```bash
git clone https://github.com/Rezaalfiah/Ner-Skripsi.git
cd Ner-Skripsi
```

### Python 3.10 di Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Buka [http://127.0.0.1:5000](http://127.0.0.1:5000). Untuk menjalankan aplikasi lagi, cukup gunakan perintah terakhir.

### Docker

```bash
docker build -t ner-herbal .
docker run --rm -p 7860:7860 ner-herbal
```

Buka [http://localhost:7860](http://localhost:7860).

<details>
<summary>Konfigurasi Docker untuk VPS</summary>

Secara bawaan, Gunicorn menjalankan satu worker dengan dua thread. Setiap worker memuat salinan model sendiri, jadi pertahankan satu worker jika RAM terbatas.

| Variabel | Nilai awal | Fungsi |
| --- | ---: | --- |
| `WEB_WORKERS` | `1` | Jumlah proses Gunicorn |
| `WEB_THREADS` | `2` | Jumlah thread per worker |
| `WEB_TIMEOUT` | `180` | Batas waktu worker tidak merespons, dalam detik |
| `STATIC_CACHE_SECONDS` | `86400` | Lama penyimpanan aset statis di browser, dalam detik |
| `PORT` | `7860` | Port aplikasi di dalam container |

</details>

## Struktur proyek

| Berkas atau folder | Fungsi |
| --- | --- |
| [`app.py`](app.py) | Menjalankan aplikasi Flask, memvalidasi formulir, memecah teks menjadi token, dan menyusun hasil prediksi. |
| [`models/`](models/) | Menyimpan model BiLSTM (TensorFlow/Keras), MNB (scikit-learn), serta pemetaan token dan label. |
| [`templates/`](templates/) | Memuat halaman [Beranda](templates/index.html), [Tentang](templates/about.html), dan [Analisis](templates/analyze.html). |
| [`static/`](static/) | Menyimpan [CSS](static/css/) dan [gambar tanaman](static/images/). |
| [`requirements.txt`](requirements.txt) | Menentukan pustaka Python beserta versi yang digunakan. |
| [`Dockerfile`](Dockerfile) | Menyiapkan lingkungan Python 3.10 dan menjalankan Flask melalui Gunicorn. |

Jika mengganti `bilstm_ner_model.keras`, gunakan `ner_mappings.pkl` dari pelatihan yang sama agar kosakata dan labelnya cocok. Untuk MNB, aplikasi memuat `multinb_ner_model.pkl`. Berkas `naive_bayes_ner_model.pkl` hanya digunakan jika berkas utama tidak tersedia.

---

**Reza Alfiansyah** · Program Studi Informatika, Universitas Gunadarma
