# Eksperimen Model: Scikit-learn vs Gemini API untuk Sentiment Analysis

Eksperimen ini membandingkan dua cara mengklasifikasikan sentimen ulasan pelanggan e-commerce (positif/negatif):
model klasik Machine Learning yang dilatih sendiri dengan **Scikit-learn**, dan Large Language Model **Gemini** yang dipakai lewat prompting tanpa training.
Kedua pendekatan dievaluasi pada **test set yang sama**, lalu hasilnya dipakai untuk menyusun rekomendasi technical approach.

| Bagian | Lokasi |
|---|---|
| Notebook eksperimen (kedua pendekatan) | [`notebook/experiment_notebook.ipynb`](notebook/experiment_notebook.ipynb) |
| Dataset asli (tidak diubah) | [`data/customer_reviews_sentiment.csv`](data/customer_reviews_sentiment.csv) |
| Test set yang dipakai bersama | [`results/test_set.csv`](results/test_set.csv) |
| Prediksi per pendekatan | [`results/classic_predictions.csv`](results/classic_predictions.csv), [`results/gemini_zero_shot_predictions.csv`](results/gemini_zero_shot_predictions.csv), [`results/gemini_few_shot_predictions.csv`](results/gemini_few_shot_predictions.csv) |
| Tabel perbandingan | [`results/model_comparison.csv`](results/model_comparison.csv) |
| Grafik | [`documentation/model_comparison_summary.png`](documentation/model_comparison_summary.png), [`documentation/confusion_matrices.png`](documentation/confusion_matrices.png) |

---

## 1. Problem statement

**Objective.** Tim produk e-commerce ingin fitur otomatis yang mengklasifikasikan sentimen ulasan pelanggan di halaman produk.
Sebelum memilih pendekatan untuk produksi, tim butuh bukti berbasis data: pendekatan mana yang lebih akurat, dan berapa harga
(effort, kecepatan, biaya) yang harus dibayar untuk akurasi tersebut.

**Target/label.** Kolom `sentiment`, klasifikasi biner:
- `positif`: pelanggan puas atau memuji produk, pengiriman, atau pelayanan.
- `negatif`: pelanggan kecewa, mengeluh, atau melaporkan masalah.

**Batasan dan asumsi.**
- Hanya memakai dataset yang dibagikan. File asli di `data/` hanya dibaca, tidak pernah diubah.
- Ulasan berbahasa Indonesia, berupa kalimat pendek (43 sampai 71 karakter). Tidak ada label netral, jadi ulasan campuran dipaksa ke salah satu label.
- Kolom `product_name` dan `review_id` tidak dipakai sebagai fitur. Sentimen ditentukan dari teks ulasan saja.
- Model klasik dibatasi pada model ringan (TF-IDF + Logistic Regression). Deep learning tidak dipakai, sesuai ketentuan tugas.
- Gemini dipakai tanpa training dan tanpa fine-tuning, hanya dengan prompt (zero-shot dan few-shot).
- Biaya dihitung dengan harga tier berbayar Gemini 3.5 Flash-Lite (USD 0,30 per 1 juta token input, USD 2,50 per 1 juta token output). Eksperimen sendiri berjalan di free tier.

## 2. Dataset

- 200 baris, 4 kolom: `review_id`, `product_name`, `review_text`, `sentiment`. Tidak ada missing value.
- Distribusi label: 110 positif (55%), 90 negatif (45%), cukup seimbang.
- **Temuan penting: hanya ada 40 kalimat ulasan unik** (20 positif, 20 negatif). Kalimat yang sama diulang dengan `review_id` dan `product_name` berbeda. Labelnya konsisten (tidak ada kalimat sama dengan label berbeda).

**Dampak temuan ini pada pembagian data.** Jika data dibagi acak per baris, 98,3% kalimat di test set ternyata juga ada di training set (*data leakage*).
Model klasik dengan split seperti itu mendapat accuracy **1,000**, tetapi angka itu hanya menunjukkan model menghafal kalimat, bukan memahami ulasan baru.

Karena itu eksperimen memakai **group split berdasarkan kalimat unik**:
- 40 kalimat unik dibagi 70% train / 30% test secara stratified (`random_state=42`).
- Train: 145 baris (28 kalimat unik). Test: **55 baris (12 kalimat unik; 30 negatif, 25 positif)**.
- Tidak ada satu pun kalimat test yang muncul di train.
- Test set ini disimpan di `results/test_set.csv` dan dipakai **sama persis** untuk model klasik dan Gemini.

## 3. Ringkasan eksperimen

### Pendekatan 1: Model klasik (Scikit-learn)
- **Preprocessing:** lowercase + TF-IDF unigram dan bigram (`TfidfVectorizer(ngram_range=(1, 2))`).
- **Model:** `LogisticRegression(max_iter=1000)`, baseline yang cepat, ringan, dan mudah dijelaskan.
- **Training:** 55 ms pada laptop biasa. **Prediksi:** 0,089 ms per ulasan.

### Pendekatan 2: LLM API (Gemini)
- **Model:** `gemini-3.5-flash-lite`, model Gemini paling murah dan cepat, cukup untuk klasifikasi kalimat pendek.
- **System instruction:** peran sebagai analis sentimen ulasan e-commerce Indonesia, definisi kedua label, dan aturan format: jawab hanya satu kata `positif` atau `negatif`.
- **Dua teknik prompt:**
  - *Zero-shot*: hanya ulasan yang diklasifikasikan.
  - *Few-shot*: ditambah 4 contoh berlabel (2 positif, 2 negatif) yang diambil **hanya dari training set**, supaya tidak ada kebocoran dari test set.
- **Parameter:**

| Parameter | Nilai | Alasan |
|---|---|---|
| `temperature` | `0.0` | Klasifikasi butuh jawaban konsisten dan deterministik, bukan kreativitas. Ulasan yang sama sebaiknya selalu mendapat label yang sama. |
| `max_output_tokens` | tidak dibatasi | Model Gemini 3.x bisa memakai *thinking tokens*; batas terlalu kecil berisiko menghasilkan jawaban kosong. Format satu kata sudah membuat output hanya 2 token. |
| Satu request per ulasan | 55 request per teknik | Agar latency dan pemakaian token per ulasan bisa diukur. |
| Retry + jeda 1 detik | maksimal 6 kali | Menangani rate limit free tier (error 429) tanpa menghentikan eksperimen. |

- Jawaban model diparsing ke label. Jawaban di luar format dihitung sebagai `tidak_valid` (salah). Hasilnya: **0 jawaban tidak valid** dari 110 request.

## 4. Hasil evaluasi

Test set: 55 ulasan (12 kalimat unik). Precision, Recall, dan F1 dihitung dengan `positif` sebagai kelas positif. F1 macro = rata-rata F1 kedua kelas.

| Pendekatan | Accuracy | Precision (positif) | Recall (positif) | F1 (positif) | F1 macro | Perlu training | Latency per ulasan | Biaya per 1.000 ulasan |
|---|---|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0,764 | 0,658 | 1,000 | 0,794 | 0,759 | Ya | 0,089 ms | USD 0 (jalan di server sendiri) |
| Gemini zero-shot | **1,000** | **1,000** | **1,000** | **1,000** | **1,000** | Tidak | 618 ms | USD 0,042 |
| Gemini few-shot | **1,000** | **1,000** | **1,000** | **1,000** | **1,000** | Tidak | 521 ms | USD 0,069 |

![Perbandingan metrik](documentation/model_comparison_summary.png)

### Confusion matrix

![Confusion matrix](documentation/confusion_matrices.png)

| Pendekatan | Negatif benar | Negatif dianggap positif | Positif dianggap negatif | Positif benar |
|---|---|---|---|---|
| TF-IDF + Logistic Regression | 17 | **13** | 0 | 25 |
| Gemini zero-shot | 30 | 0 | 0 | 25 |
| Gemini few-shot | 30 | 0 | 0 | 25 |

### Interpretasi metrik

- **Accuracy.** Model klasik benar pada 76,4% ulasan (42 dari 55). Kedua varian Gemini benar pada semua ulasan.
- **Precision (positif) 0,658 pada model klasik.** Dari 38 ulasan yang diprediksi positif oleh model klasik, 13 sebenarnya keluhan. Artinya sekitar 1 dari 3 label "positif" dari model klasik tidak bisa dipercaya. Ini kesalahan paling berbahaya bagi tim produk, karena keluhan pelanggan tersamar sebagai pujian dan tidak ditindaklanjuti.
- **Recall (positif) 1,000 pada semua pendekatan.** Semua ulasan positif berhasil ditemukan. Tetapi pada model klasik ini terjadi karena model condong menebak "positif", bukan karena model benar-benar paham. Recall kelas *negatif* model klasik hanya 0,567 (17 dari 30 keluhan terdeteksi).
- **F1.** F1 positif model klasik (0,794) terlihat lumayan karena recall-nya sempurna, tetapi F1 macro (0,759) lebih jujur menunjukkan bahwa model lemah di kelas negatif. Gemini mendapat 1,000 di kedua ukuran.
- **Confusion matrix.** Seluruh kesalahan model klasik ada di satu kotak: negatif dianggap positif. Tidak ada kesalahan ke arah sebaliknya.
- **Zero-shot vs few-shot.** Akurasinya sama-sama sempurna, jadi contoh tambahan tidak menambah akurasi pada data ini. Namun few-shot memakai token input 75% lebih banyak (214 vs 122 token per request), sehingga biayanya sekitar 1,7 kali lebih mahal.

### Analisis kesalahan prediksi

Model klasik hanya salah pada **2 kalimat**, tetapi kalimat itu muncul berulang kali (7 dan 6 baris) sehingga menghasilkan 13 kesalahan:

| Kalimat (label asli: negatif) | Diprediksi | Penyebab yang paling mungkin |
|---|---|---|
| "Respon penjual lambat dan terkesan tidak peduli komplain." | positif (7 baris) | Kata "respon" di training hanya muncul di ulasan positif ("Respon cepat kalau ada pertanyaan..."). Model tidak paham bahwa "lambat" dan "tidak peduli" membalik makna. |
| "Ukuran dan warna berbeda dari pesanan, sangat kecewa." | positif (6 baris) | Kata "kecewa" tidak pernah muncul di training (yang ada "mengecewakan", termasuk dalam frasa positif "tidak mengecewakan"). Sebaliknya "sangat" dan "ukuran" lebih sering muncul di ulasan positif ("Sangat puas...", "ukuran pas"). |

Fitur dengan bobot negatif terbesar pada model klasik juga menunjukkan masalahnya: kata seperti `yang`, `sudah`, dan `seperti` ikut dianggap tanda negatif. Kata-kata ini tidak bermakna sentimen; model hanya belajar kebetulan statistik dari 28 kalimat training.

Gemini tidak membuat kesalahan karena sudah memahami bahasa Indonesia, termasuk kata yang tidak ada di data training (misalnya "kecewa") dan negasi ("tidak peduli").

### Robustness: apakah hasil model klasik stabil?

Group split diulang dengan 30 `random_state` berbeda. Accuracy model klasik **rata-rata 0,655** (standar deviasi 0,150), dengan rentang **0,421 sampai 1,000**.
Artinya hasil 0,764 pada split utama bukan hasil terburuk, dan performa model klasik sangat bergantung pada kalimat mana yang kebetulan masuk training.
Dengan hanya 40 kalimat unik, model klasik tidak punya cukup variasi kata untuk belajar.

## 5. Analisis trade-off dan limitation

### Performa
Gemini jelas lebih unggul: accuracy dan F1 macro 1,000 dibanding 0,764 dan 0,759 pada model klasik. Selisih terbesar ada pada deteksi keluhan (recall negatif 1,000 vs 0,567).

### Effort implementasi
| Aspek | Model klasik | Gemini |
|---|---|---|
| Butuh data berlabel | Ya, dan banyak (40 kalimat unik terbukti kurang) | Tidak; cukup prompt dan 0 sampai 4 contoh |
| Langkah kerja | Siapkan data, split, vektorisasi, training, tuning, simpan model, retraining saat data baru | Tulis prompt, panggil API, parsing jawaban |
| Kebutuhan keahlian | Pemahaman ML (fitur, overfitting, leakage) | Prompt engineering dan penanganan error API |

### Kecepatan
- Model klasik: **0,089 ms per ulasan** (sekitar 7.000 kali lebih cepat), training 55 ms, jalan offline di CPU biasa.
- Gemini: **521 sampai 618 ms per ulasan** rata-rata, maksimum sekitar 1,3 detik, tergantung jaringan dan beban server. Untuk 55 ulasan butuh sekitar 30 detik waktu API, ditambah jeda rate limit.

### Biaya
- Model klasik: praktis gratis setelah dilatih (hanya biaya server yang sudah ada).
- Gemini zero-shot: sekitar **USD 0,042 per 1.000 ulasan**, atau sekitar USD 42 per 1 juta ulasan. Few-shot sekitar USD 0,069 per 1.000 ulasan.
- Biaya Gemini bertambah lurus dengan volume ulasan dan panjang prompt. Untuk volume ulasan e-commerce pada umumnya biaya ini kecil, tetapi tetap biaya berulang yang tidak ada pada model klasik.

### Limitation model klasik
- Tidak memahami makna: kata baru yang tidak ada di training (misalnya "kecewa") tidak dikenali, dan negasi ("tidak peduli", "tidak mengecewakan") sering salah ditangkap.
- Mempelajari korelasi palsu (`yang`, `sudah` dianggap negatif).
- Sangat sensitif terhadap pembagian data (accuracy 0,42 sampai 1,00 antar split) karena data unik terlalu sedikit.
- Cenderung bias ke kelas positif pada split ini, sehingga keluhan terlewat.

### Limitation Gemini
- **Test set kecil dan mudah.** 100% didapat dari 12 kalimat unik yang pendek, jelas, dan tanpa sarkasme, slang berat, typo, atau ulasan campuran. Angka ini belum menjamin akurasi 100% pada ulasan nyata.
- **Tergantung layanan eksternal:** butuh internet dan API key, bisa terkena rate limit (429) atau gangguan server (503), dan versi model bisa berubah atau dihentikan oleh penyedia sehingga hasil bisa bergeser.
- **Latency ratusan milidetik** per ulasan; tidak cocok jika butuh ribuan prediksi per detik secara sinkron.
- **Privasi data:** teks ulasan dikirim ke pihak ketiga, perlu dicek terhadap kebijakan data perusahaan.
- **Risiko format jawaban:** pada eksperimen ini 0 jawaban tidak valid, tetapi LLM tetap bisa sesekali menjawab di luar format, sehingga parsing dan validasi tetap wajib.
- Temperature 0 membuat hasil sangat konsisten, tetapi tidak dijamin 100% deterministik antar waktu atau versi model.

## 6. Rekomendasi technical approach

**Rekomendasi: kembangkan Pendekatan 2 (Gemini) dengan prompt zero-shot sebagai pendekatan utama.**

Alasan:
1. **Performa jauh lebih baik dan lebih aman bagi bisnis.** Gemini mengklasifikasikan semua ulasan test dengan benar, sedangkan model klasik meloloskan 13 dari 30 keluhan sebagai ulasan positif. Untuk fitur sentimen, keluhan yang terlewat adalah kesalahan yang paling merugikan.
2. **Data yang tersedia tidak cukup untuk model klasik.** Dengan 40 kalimat unik, model klasik tidak stabil (accuracy 0,42 sampai 1,00 tergantung split). Gemini tidak membutuhkan data training sama sekali, sehingga fitur bisa dibangun sekarang tanpa menunggu proses pelabelan data.
3. **Zero-shot dipilih daripada few-shot.** Akurasinya sama (1,000), tetapi zero-shot memakai token 43% lebih sedikit sehingga biayanya sekitar 40% lebih murah, dan prompt-nya lebih sederhana dirawat.
4. **Biaya dan latency masih bisa diterima untuk use case ini.** Sekitar USD 0,04 per 1.000 ulasan. Klasifikasi sentimen ulasan tidak harus real-time: ulasan bisa diproses di belakang layar (asynchronous) setelah dikirim pelanggan, sehingga latency sekitar 0,6 detik tidak terasa oleh pengguna.

Saran implementasi produksi:
- Proses ulasan secara **asynchronous/batch**, dengan retry untuk error 429/503.
- **Cache** hasil berdasarkan teks ulasan, karena ulasan yang identik sering muncul (pada dataset ini 160 dari 200 baris adalah duplikat), sehingga biaya API bisa turun drastis.
- Validasi format jawaban; jawaban tidak valid atau API gagal ditandai "perlu review manual" agar tidak ada label yang salah tanpa disadari.
- Uji ulang pada **sampel ulasan nyata yang lebih besar dan beragam** (sarkasme, slang, typo, ulasan campuran) sebelum rilis, karena test set eksperimen ini kecil.
- Simpan hasil prediksi Gemini yang sudah dicek manusia sebagai data berlabel. Jika volume ulasan kelak sangat besar sehingga biaya API signifikan, data itu bisa dipakai untuk melatih model klasik yang lebih kuat sebagai alternatif murah, dan model klasik tidak dianjurkan dipakai sekarang dengan data yang ada.

## 7. Cara menjalankan

**Kebutuhan:** Python 3.10+ (diuji dengan Python 3.12) dan API key Gemini dari [Google AI Studio](https://aistudio.google.com/apikey).

```bash
# 1. Install library
pip install -r requirements.txt

# 2. Buat file .env dari contoh, lalu isi GEMINI_API_KEY
copy .env.example .env          # Windows (Mac/Linux: cp .env.example .env)

# 3. Jalankan seluruh notebook dari terminal
python -m jupyter nbconvert --to notebook --execute --inplace notebook/experiment_notebook.ipynb
```

Atau buka `notebook/experiment_notebook.ipynb` di VS Code / Jupyter lalu pilih **Run All**.

Catatan:
- Hasil Gemini sudah tersimpan di `results/`. Selama `USE_SAVED_GEMINI_RESULTS = True`, notebook memakai hasil tersimpan sehingga bisa dijalankan ulang **tanpa API key dan tanpa biaya**. Untuk memanggil Gemini lagi, hapus file `results/gemini_*_predictions.csv` atau ubah nilainya menjadi `False`.
- Model Gemini bisa diganti lewat `LLM_MODEL` di file `.env`.
- File `.env` berisi API key dan sudah masuk `.gitignore`, jadi tidak ikut ter-upload ke GitHub.

## 8. Struktur project

```
assignment-model-experiment-yudha/
├── data/
│   └── customer_reviews_sentiment.csv      # dataset asli (tidak diubah)
├── notebook/
│   └── experiment_notebook.ipynb           # seluruh eksperimen dan evaluasi
├── results/                                # test set, prediksi, tabel perbandingan
├── documentation/
│   ├── model_comparison_summary.png
│   └── confusion_matrices.png
├── .env.example
├── README.md
└── requirements.txt
```
