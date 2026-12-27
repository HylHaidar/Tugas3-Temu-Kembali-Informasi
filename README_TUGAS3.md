# Tugas 3 — Semantic & Hybrid Search Berita Premier League

Dataset 500 artikel ANTARA News dari Tugas 1/Tugas 2 dipertahankan. Implementasi lama BM25 dan TF-IDF tetap berada di `src/` dan `app.py`.

## Instalasi
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements_tugas3.txt
```

## Prototipe Tugas 3
```bash
streamlit run app_tugas3.py
```
Model default: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. Pada eksekusi pertama model diunduh dari Hugging Face; embedding dokumen disimpan di `embeddings/` untuk penggunaan berikutnya.

## Evaluasi
1. Jalankan `python evaluation/create_judgment_pool.py` untuk membentuk kumpulan kandidat dari Top-30 BM25, Top-30 Semantic, dan kandidat regex Tugas 2.
2. Buka `evaluation/qrels_template_pooled.csv`. Nilai `relevance`: `1` relevan, `0` tidak relevan. Periksa judul dan isi berita; jangan hanya mengandalkan kata kunci. Simpan sebagai `evaluation/qrels.csv`. Template `qrels_template_7000_baris.csv` juga tersedia jika ingin melakukan penilaian menyeluruh pada seluruh dokumen.
3. Jalankan `python evaluation/evaluate_tugas3.py`. Laporkan bahwa Recall/MAP dihitung terhadap dokumen yang sudah dinilai (pooled judgments) jika menggunakan pool, bukan mengklaim seluruh 500 dokumen telah dianotasi.

File `kandidat_qrels_regex_perlu_verifikasi.csv` hanya daftar kandidat awal dari pola regex Tugas 2, BUKAN ground truth final. Periksa manual sebelum digunakan.

## Metode
- BM25: implementasi Tugas 2 (k1=1.2, b=0.75).
- Semantic: Sentence Transformers multilingual, cosine similarity pada embedding ternormalisasi.
- Hybrid: Reciprocal Rank Fusion, RRF k=60.
- Metrik: Precision@5, Recall@5, MRR, MAP.

Catatan: skor BM25, cosine similarity, dan RRF berada pada skala berbeda; bandingkan kualitas ranking melalui metrik evaluasi, bukan besar skor mentah.
