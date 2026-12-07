================================================================================
README KELOMPOK E — FINAL PROJECT NATURAL LANGUAGE PROCESSING (NLP)
================================================================================

1. IDENTITAS KELOMPOK & PROJECT
--------------------------------------------------------------------------------
Nomor Kelompok   : Kelompok E
Program Studi    : Teknologi Sains Data
Fakultas         : Fakultas Teknologi Maju dan Multidisiplin (FTMM)
Universitas      : Universitas Airlangga
Dosen Pengampu   : Dr. Maryamah, S.Kom.

Anggota Kelompok :
1. Muhammad Firdaus                    (NIM: 164241030)
2. Mahad Madani Rafan                  (NIM: 164241065)
3. Jessica Mercy Assa                  (NIM: 164241036)
4. Mirza Nabila Ramadhani Handoko      (NIM: 164241013)
5. Muhammad Nauval Martha Aryasetya    (NIM: 164231064)

Judul Project    :
SISTEM PENCARIAN INFORMASI PENGETAHUAN ISLAMI BERBASIS RETRIEVAL-AUGMENTED
GENERATION MENGGUNAKAN METODE NOMIC-EMBED-TEXT-V2-MOE (AL-MIZAN v2)

Deskripsi Singkat:
AL-MIZAN v2 merupakan sistem Information Retrieval (IR) dan Retrieval-Augmented
Generation (RAG) berbahasa Indonesia penuh dengan total 36.525 dokumen bersih
dari tiga sumber korpus berbeda:
- Tanya-Jawab IslamQA Indonesia (https://islamqa.info/id) : 5.968 dokumen
- Al-Qur'an Terjemahan Kemenag RI (AlQuran Cloud API)    : 6.236 ayat
- Koleksi Hadis 5 Kitab Utama Bahasa Indonesia           : 24.321 hadis

Sistem mengevaluasi 12 metode retrieval (4 kategori x 3 metode) pada ketiga
dataset, melakukan peningkatan (improving) Multi-View Weighted Ensemble (MV1),
menguji 5 model LLM lokal melalui Ollama, dan menyajikan hasilnya melalui
antarmuka web interaktif berbasis FastAPI.

--------------------------------------------------------------------------------
2. DAFTAR LIBRARY & MODEL YANG DIGUNAKAN
--------------------------------------------------------------------------------
Lingkungan Python : Python 3.11 (kompatibel juga dengan Jupyter Notebook)

Library Python (beserta versi teruji):
- fastapi==0.136.3              (Backend REST API & SSE streaming web server)
- uvicorn==0.49.0               (ASGI server untuk menjalankan aplikasi FastAPI)
- pydantic==2.13.4              (Validasi skema request/response API)
- pandas==2.3.3                 (Pengolahan korpus CSV & tabel evaluasi)
- numpy==2.4.6                  (Komputasi vektor & metrik evaluasi IR)
- scipy==1.17.1                 (Komputasi matriks sparse & statistik)
- scikit-learn==1.9.0           (TF-IDF Sublinear Vectorizer & evaluasi teks)
- rank-bm25==0.2.2              (BM25 Okapi & BM25+ lexical retriever)
- gensim==4.4.0                 (Pelatihan Word2Vec & Doc2Vec PV-DBOW lokal)
- PySastrawi==1.2.1             (Stemming & normalisasi kata Bahasa Indonesia)
- torch==2.9.1+cu128            (akselerasi GPU CUDA untuk neural IR & reranker)
- transformers==5.24.1          (Model SPLADE multilingual sparse encoder)
- sentence-transformers==6.3.0  (Bi-encoder E5-Small, BGE-M3, Cross-Encoder MiniLM)
- ollama==0.6.3                 (Klien lokal embedding & inferensi LLM)
- matplotlib==3.11.2            (Visualisasi grafik EDA, benchmark IR/LLM, ablasi)
- python-docx==1.2.0            (Pembuatan laporan ilmiah format resmi .docx)
- beautifulsoup4==4.14.3        (Ekstraksi HTML & JSON-LD scraping islamqa.info/id)
- httpx==0.29.0                 (Klien HTTP asinkron pengumpulan dataset)
- tqdm==4.67.1                  (Indikator progres pipeline pemrosesan data)

Model Retrieval & Embedding:
- Nomic-Embed-v2-MoE (Ollama: nomic-embed-text-v2-moe:latest, 768-dim MoE) [Terpilih #1]
- BAAI/bge-m3 (1024-dim dense bi-encoder; dipakai juga pada Improving MV1)
- intfloat/multilingual-e5-small (384-dim dense bi-encoder)
- opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1 (SPLADE)
- cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 (Two-stage reranker)
- Word2Vec (TF-IDF weighted) & Doc2Vec (PV-DBOW) terlatih pada korpus Indonesia

Model LLM Lokal (via Ollama):
- gemma3:4b       (Google DeepMind Gemma 3 4B Instruct)    [Terpilih #1]
- qwen2.5:3b      (Alibaba Cloud Qwen 2.5 3B Instruct)
- granite3.3:2b   (IBM Research Granite 3.3 2B Instruct)
- phi3.5:3.8b     (Microsoft Phi-3.5 Mini 3.8B Instruct)
- llama3.2:3b     (Meta AI Llama 3.2 3B Instruct)

--------------------------------------------------------------------------------
3. STRUKTUR FOLDER & FILE PENTING
--------------------------------------------------------------------------------
- data/                  : Korpus bersih Bahasa Indonesia (islamqa.csv, quran.csv,
                           hadith.csv) serta ground truth (qrels_question.csv,
                           qrels_quran.csv, qrels_hadith.csv).
- embeddings/            : Vektor embedding tersimpan untuk percepatan inferensi.
- islamqa_rag/           : Paket inti Python (config.py, data.py, retrievers.py,
                           pipeline.py, generator.py, evaluation.py).
- scripts/               : Skrip pipeline lengkap mulai dari scraping data hingga
                           pembuatan laporan:
                           * scrape_islamqa_id.py
                           * prepare_indonesian_corpora.py
                           * build_qrels_id.py
                           * build_indices_id.py
                           * run_retrieval_benchmark_id.py
                           * run_improving_multiview.py
                           * add_prf1_metrics.py
                           * run_llm_benchmark.py
                           * generate_flowchart_v2.py
                           * build_final_report.py
- notebooks/             : Jupyter Notebook eksperimen yang telah dijalankan
                           (beserta tabel output sel & grafik matplotlib):
                           * 01_corpus_groundtruth.ipynb (Korpus ID, Qrels, & EDA)
                           * 02_retrieval_rag.ipynb      (Uji Retrieval & RAG Gemma 3 4B)
                           * 03_evaluasi_metode.ipynb    (Evaluasi 12 IR & Improving MV1)
                           * 04_evaluasi_llm.ipynb       (Evaluasi 5 Model LLM Lokal)
- web/                   : Aplikasi web AL-MIZAN v2 (server.py & static/).
- outputs/               : Hasil CSV/JSON evaluasi 12 IR x 5 LLM & grafik PNG
                           hasil eksekusi notebook.
- Laporan/               : Laporan resmi Kelompok E.docx & Kelompok E.pdf.

--------------------------------------------------------------------------------
4. TATA CARA PENGGUNAAN CODE & APLIKASI WEB
--------------------------------------------------------------------------------
Langkah A — Persiapan Environment & Model Ollama
1. Pastikan Python 3.11 dan Ollama sudah terpasang.
2. Instal library Python yang dibutuhkan (lihat Bagian 2), misalnya via pip:
   pip install -r requirements.txt
3. Jalankan layanan Ollama pada terminal terpisah:
   ollama serve
4. Unduh model embedding dan LLM yang digunakan:
   ollama pull nomic-embed-text-v2-moe
   ollama pull gemma3:4b
   (Opsional untuk ulang benchmark 5 LLM: qwen2.5:3b, granite3.3:2b, phi3.5:3.8b, llama3.2:3b)

Langkah B — Menjalankan Aplikasi Web AL-MIZAN v2 (Siap Pakai)
Karena korpus (data/) dan indeks Nomic-v2 (embeddings/*_nomic-v2.npy) sudah
disediakan, aplikasi web dapat langsung dijalankan dari folder root project:
1. Pastikan `ollama serve` aktif di latar belakang.
2. Jalankan server FastAPI:
   python -m uvicorn web.server:app --host 127.0.0.1 --port 8000
3. Buka browser dan akses:
   http://127.0.0.1:8000
4. Fitur web meliputi pencarian semantik bebas + ringkasan RAG streaming dengan
   sitasi klik-langsung ([QA-...], [QS ...], [kitab:nomor]), panel 60 soal uji
   ground truth, peramban 114 surah Al-Qur'an, 5 kitab hadis, 11 kategori
   IslamQA ID, serta drawer Benchmark 12 IR x 5 LLM & Metodologi.

Langkah C — Menjalankan Ulang Pipeline Eksperimen dari Awal (Opsional)
Jalankan skrip pada folder root secara berurutan jika ingin mereplikasi seluruh
eksperimen end-to-end:
1. python scripts/scrape_islamqa_id.py          # Scraping sitemap islamqa.info/id
2. python scripts/prepare_indonesian_corpora.py # Pembersihan 3 korpus & statistik EDA
3. python scripts/build_qrels_id.py             # Konstruksi qrels & 60 soal uji
4. python scripts/build_indices_id.py           # Pembuatan indeks 6 model embedding/sparse
5. python scripts/run_retrieval_benchmark_id.py # Evaluasi 12 metode IR pada 3 dataset
6. python scripts/run_improving_multiview.py    # Eksperimen Improving Multi-View (MV1-MV3)
7. python scripts/add_prf1_metrics.py           # Perhitungan metrik P@5, R@5, dan F1@5
8. python scripts/run_llm_benchmark.py          # Benchmark 5 model LLM lokal (Ollama)
9. python scripts/execute_notebooks_v2.py       # Eksekusi 4 notebook di notebooks/ & simpan plot output sel
10. python scripts/generate_flowchart_v2.py     # Pembuatan diagram alur metodologi hitam-putih
11. python scripts/build_final_report.py        # Pembuatan Laporan Kelompok E.docx sesuai template resmi
================================================================================
