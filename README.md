---
title: NER Tanaman Herbal
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
---

# NER untuk abstrak penelitian tanaman herbal

Dalam skripsi ini, saya membandingkan dua model *Named Entity Recognition* (NER) untuk mengenali istilah penting dalam abstrak penelitian tanaman herbal berbahasa Indonesia.

Aplikasi web ini menandai nama tanaman, senyawa, metode pengujian, dan istilah lain dengan warna yang berbeda. Dengan begitu, pembaca bisa menemukan istilah yang dicari sekaligus melihat konteksnya dalam kalimat asli.

## Contoh hasil analisis

Coba masukkan kalimat ini ke kolom **Abstrak**.

> Penelitian ini menguji aktivitas antioksidan ekstrak daun kelor.

Berikut hasil yang ditampilkan aplikasi saat kalimat tersebut diproses dengan masing-masing model.

| Model | Efek (`EFFECT`) | Terapi (`TREATMENT`) |
| --- | --- | --- |
| BiLSTM | aktivitas antioksidan | ekstrak daun kelor |
| Multinomial Naive Bayes (MNB) | aktivitas antioksidan | ekstrak daun |

MNB melewatkan kata *kelor* pada contoh ini. Saat memeriksa hasil, perhatikan juga apakah sorotan sudah mencakup seluruh frasa.

## Cara mencoba

1. Buka [demo aplikasi](https://named-entity-recognition-toga.web.id/) atau [jalankan aplikasi di komputer sendiri](#menjalankan-aplikasi). Pilih **Mulai Analisis**.
2. Isi judul jurnal, nama penulis, tahun terbit, dan abstrak. Semua kolom wajib diisi. Model hanya menganalisis isi abstrak.
3. Pilih **BiLSTM** atau **Multinomial Naive Bayes (MNB)**, lalu klik **Proses Analisis NER**.
4. Untuk membandingkan hasilnya, pilih model lain dan proses kembali abstrak yang sama.

Batas panjang abstrak adalah **10.000 karakter dan 1.000 token**. Tanda baca juga dihitung sebagai token. Jika teks yang disalin dari PDF berisi deretan simbol yang sulit dibaca, periksa kembali bagian itu di dokumen aslinya.

### Membaca hasil

Sorotan warna menunjukkan setiap kemunculan entitas dalam teks asli. **Tabel Klasifikasi** mengelompokkan temuan berdasarkan kategori. Di **Detail Entitas Unik**, frasa yang hanya berbeda huruf besar dan kecil muncul sekali dengan semua label yang terdeteksi.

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

**Mengapa *ekstrak kunyit* masuk kategori terapi?** Setelah model memberi label, aplikasi memeriksa konteks kata *ekstrak*. Jika kata berikutnya dikenali sebagai tanaman (`HERB`), aplikasi menggabungkan keduanya menjadi satu frasa `TREATMENT`. Aturan ini juga mencakup bagian tanaman seperti *daun* atau *rimpang* di antara keduanya. Jika *kunyit* muncul sendiri, aplikasi mempertahankan label dari model.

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

Skor F1 yang tampil di aplikasi berasal dari evaluasi tersebut. Skor ini belum mencakup aturan tambahan untuk frasa seperti *ekstrak kunyit*. Aplikasi hanya menandai istilah dalam teks dan tidak menilai khasiat tanaman atau memberi saran medis.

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

## Catatan pengembangan

- [`app.py`](app.py) menangani validasi formulir, tokenisasi, prediksi, dan penyusunan hasil. Tampilan halaman ada di [`templates/`](templates/) serta [`static/`](static/).
- Jika mengganti `bilstm_ner_model.keras`, gunakan `ner_mappings.pkl` dari pelatihan yang sama agar kosakata dan labelnya cocok. Untuk MNB, aplikasi memuat `multinb_ner_model.pkl` dan hanya memakai `naive_bayes_ner_model.pkl` jika berkas utama tidak tersedia.
- Notebook pelatihan dan data uji beranotasi tidak disertakan, sehingga hasil evaluasi skripsi belum bisa dihitung ulang dari repositori ini saja.
- Berkas di [`tests/`](tests/) menguji pengumpulan artikel dan memerlukan `scraping_toga.py` serta `scholar_api_toga.py` yang belum tersedia di repositori ini. Untuk memeriksa prediksi kedua model, gunakan [contoh hasil analisis](#contoh-hasil-analisis) di atas.

---

**Reza Alfiansyah** · Program Studi Informatika, Universitas Gunadarma
