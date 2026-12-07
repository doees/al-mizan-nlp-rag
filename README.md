# AL-MIZAN v2 — Sistem Pencarian Informasi & RAG Pengetahuan Islami (100% Bahasa Indonesia)

**AL-MIZAN** adalah proyek akhir mata kuliah *Natural Language Processing* (Kelompok E — Teknologi Sains Data, FTMM Universitas Airlangga) yang membangun sistem *Information Retrieval* (IR) dan *Retrieval-Augmented Generation* (RAG) berbahasa Indonesia penuh pada **36.525 dokumen Islami terverifikasi** (`5.968` tanya-jawab `islamqa.info/id`, `6.236` ayat Al-Qur'an terjemahan resmi Kemenag RI + Arab Uthmani, dan `24.321` hadis bersih dari 5 kitab utama).

---

## Ringkasan Eksperimen (12 Metode IR × 5 Model LLM)

### 1. Perbandingan 12 Metode Retrieval pada 3 Dataset
Seluruh metode dievaluasi terpisah pada `IslamQA ID` (30 soal asli + 30 soal parafrase Bahasa Indonesia), `Al-Qur'an ID` (300 query terstratifikasi), dan `Hadis ID` (300 query terverifikasi) dengan `Macro Composite = 0.40·MRR@10 + 0.30·nDCG@10 + 0.30·Recall@10`.

| Kategori | Metode | Asli MRR | Parafrase MRR | Al-Qur'an MRR | Hadis MRR | Macro Composite | Latensi (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| Dense Bi-Encoder | **Nomic-Embed-v2-MoE ★** | **1.0000** | 0.5006 | **0.2007** | 0.0599 | **0.3543** | 35.3 |
| Dense Bi-Encoder | **BGE-M3 (1024d)** | 0.9667 | **0.5905** | 0.1515 | 0.0603 | 0.3534 | 18.5 |
| Hybrid & Improving | **Weighted 3-Way Hybrid (0.10/0.20/0.70)** | **1.0000** | 0.4835 | 0.1690 | 0.0660 | 0.3499 | 60.6 |
| Hybrid Fusion | **Hybrid RRF Setara (BM25 + Nomic-v2)** | 0.9667 | 0.3530 | 0.1641 | **0.0732** | 0.3207 | 46.0 |
| Two-Stage Rerank | **Cross-Encoder mmarco-MiniLM (Nomic-v2)** | **1.0000** | 0.2648 | 0.1506 | 0.0617 | 0.2976 | 194.1 |
| Leksikal / Sparse | **BM25+** | 0.9667 | 0.2365 | 0.1203 | 0.0370 | 0.2685 | 8.1 |
| Leksikal / Sparse | **BM25 Okapi** | 0.9667 | 0.2329 | 0.1193 | 0.0380 | 0.2677 | 10.6 |
| Dense Bi-Encoder | **Multilingual-E5-Small** | **1.0000** | 0.2700 | 0.0842 | 0.0410 | 0.2601 | 10.9 |
| Neural Sparse | **Multilingual SPLADE** | 0.9667 | 0.2233 | 0.0554 | 0.0266 | 0.2395 | 17.2 |
| Leksikal / Sparse | **TF-IDF (Sublinear)** | 0.9056 | 0.1243 | 0.0926 | 0.0341 | 0.2340 | 1.5 |
| Distributional | **Doc2Vec (PV-DBOW)** | 0.8398 | 0.2361 | 0.0379 | 0.0244 | 0.2243 | 0.9 |
| Distributional | **Word2Vec (TF-IDF Weighted)** | 0.8456 | 0.1062 | 0.0877 | 0.0480 | 0.2232 | 0.7 |

**Temuan *Improving* Multi-View Ensemble**: Menggabungkan kekuatan pelengkap `Nomic-v2` (unggul di Al-Qur'an), `BGE-M3` (unggul di Parafrase), dan `BM25+` (sinyal leksikal istilah fikih di Hadis) melalui **MV1 (`0.45 Nomic + 0.45 BGE-M3 + 0.10 BM25+`)** meningkatkan **Macro Composite menjadi `0.3817`** (+42,2% di atas `BM25+`, dengan Hadis MRR@10 terbaik `0.0817` dan Parafrase MRR@10 `0.6026`).

### 2. Benchmark 5 Model LLM Lokal (30 Soal Parafrase Bahasa Indonesia)

| Peringkat | Model LLM | Pengembang | Composite Score | Presisi Sitasi | Halusinasi / Soal | Faithfulness | Answer Sim | Latensi (s) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| **1** | **`gemma3:4b` ★** | Google DeepMind | **0.7299** | **95.99%** | 0.27 | 0.7379 | **0.7015** | 6.34 |
| 2 | `qwen2.5:3b` | Alibaba Cloud | 0.6833 | 88.62% | 2.17 | 0.7055 | 0.6540 | 5.77 |
| 3 | `granite3.3:2b` | IBM Research | 0.6461 | 75.58% | 0.37 | **0.7425** | 0.6782 | 5.90 |
| 4 | `phi3.5:3.8b` | Microsoft | 0.5182 | 56.11% | 0.30 | 0.6323 | 0.6076 | 12.51 |
| 5 | `llama3.2:3b` | Meta AI | 0.4428 | 27.78% | **0.13** | 0.7241 | 0.6757 | **3.96** |

---

## Fitur Aplikasi Web AL-MIZAN v2 (`web/`)
- **Pencarian Semantik Bahasa Indonesia + Streaming RAG** (`nomic-embed-text-v2-moe` + `gemma3:4b`) lengkap dengan verifikasi sitasi klik-langsung `[QA-...]`, `[QS ...]`, `[bukhari:...]`.
- **Ayat & Hadis Hari Ini**, **Statistik Kategori & Korpus NLP**, **60 Soal Uji Ground Truth Interaktif**.
- **Pustaka Digital**: Jelajah 114 Surah Al-Qur'an Kemenag RI, 24.321 Hadis 5 Kitab, dan 5.968 Tanya-Jawab IslamQA ID dalam 11 kategori.
- **Drawer Evaluasi Riset (`12 IR × 5 LLM` & Metodologi)**.

---

## Cara Menjalankan Proyek

### 1. Menjalankan Aplikasi Web
Pastikan Ollama sudah terpasang beserta model `nomic-embed-text-v2-moe` dan `gemma3:4b`, lalu jalankan:
```bat
run_web.bat
```
Atau jalankan manual melalui Python 3.11:
```powershell
ollama serve
python -m uvicorn web.server:app --host 127.0.0.1 --port 8000
```

### 2. Reproduksi Pipeline End-to-End
```powershell
python scripts/scrape_islamqa_id.py              # 1. Scraping 5.970 artikel islamqa.info/id -> 5.968 bersih
python scripts/prepare_indonesian_corpora.py     # 2. Pembersihan & statistik 3 korpus ID (36.525 dokumen)
python scripts/build_qrels_id.py                 # 3. Ekstraksi Ground Truth ID (60 soal, 5.295 ayat, 2.676 hadis)
python scripts/build_indices_id.py               # 4. Pengindeksan Word2Vec, Doc2Vec, SPLADE, E5, Nomic, BGE-M3
python scripts/run_retrieval_benchmark_id.py     # 5. Benchmark 12 metode IR pada 3 dataset + contoh & grafik
python scripts/run_improving_multiview.py        # 6. Eksperimen lanjutan Multi-View Ensemble
python scripts/run_llm_benchmark.py              # 7. Benchmark 5 model LLM lokal Bahasa Indonesia
```
