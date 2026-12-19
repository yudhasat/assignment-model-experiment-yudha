# Eksperimen Model: Scikit-learn vs Gemini API untuk Sentiment Analysis

> Status: draft. Bagian hasil Gemini, analisis trade-off, dan rekomendasi dilengkapi setelah notebook dijalankan dengan Gemini API.

## 1. Problem statement

**Objective.** Tim produk e-commerce ingin fitur otomatis yang mengklasifikasikan sentimen ulasan pelanggan di halaman produk. Eksperimen ini membandingkan dua pendekatan (model klasik Scikit-learn vs LLM Gemini lewat prompting) pada test set yang sama, lalu memberi rekomendasi pendekatan untuk dikembangkan.

**Target/label.** Kolom `sentiment`, klasifikasi biner: `positif` atau `negatif`.

**Batasan dan asumsi.**
- Hanya memakai dataset yang dibagikan (`data/customer_reviews_sentiment.csv`), tidak diubah.
- Ulasan berbahasa Indonesia, kalimat pendek (43-71 karakter), tanpa label netral.
- Model klasik hanya model ringan (TF-IDF + Logistic Regression), tanpa deep learning.
- Gemini dipakai tanpa training (zero-shot dan few-shot prompting).

## 2. Dataset

- 200 baris, 4 kolom: `review_id`, `product_name`, `review_text`, `sentiment`. Tidak ada missing value.
- Label: 110 positif, 90 negatif.
- **Hanya 40 kalimat ulasan unik** (20 positif, 20 negatif) yang diulang dengan `review_id`/produk berbeda.

## 3. Cara menjalankan

```bash
pip install -r requirements.txt
copy .env.example .env        # lalu isi GEMINI_API_KEY di file .env
python -m jupyter nbconvert --to notebook --execute --inplace notebook/experiment_notebook.ipynb
```

Atau buka `notebook/experiment_notebook.ipynb` di VS Code lalu klik **Run All**.
