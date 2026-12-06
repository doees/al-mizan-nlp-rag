# AL-MIZAN: Sistem Pencarian Dalil & Tanya-Jawab Islami Berbasis RAG

**Final Project UAS Natural Language Processing — Kelompok E**

AL-MIZAN adalah aplikasi web pencarian informasi keislaman berbasis **Retrieval-Augmented Generation (RAG)** yang menelusuri **48.711 dokumen** terverifikasi:
- **15.750 tanya-jawab** `islamqa.info` (11 kategori + subkategori `sub_1`–`sub_5`)
- **6.236 ayat Al-Qur'an** (teks Arab Uthmani + terjemahan Sahih International)
- **26.725 hadis** dari 5 kitab utama (Bukhari, Tirmidhi, Abu Dawud, Nasa'i, Ibn Majah)

Sistem ini mendukung pertanyaan dalam **Bahasa Indonesia** maupun **Bahasa Inggris**, dilengkapi ringkasan jawaban berbasis rujukan (*streaming*) dengan sitasi klik-langsung ke sumber asli.

---

## Pemilihan Model Terbaik (Evaluasi 5 Retriever × 5 LLM)

### 1. Evaluasi 5 Metode Retrieval (`notebooks/03_evaluasi_metode.ipynb`)

Soal uji: 25 soal asli + 25 soal parafrase (`Q01`–`Q50`), serta sampel acak 1.000 query ayat & 1.000 query hadis (`seed = 42`).

| Tugas | TF-IDF | BM25 | **Dense** | Hybrid | Rerank |
|---|---:|---:|---:|---:|---:|
| Pertanyaan Asli (MRR) | 0,824 | 0,947 | **1,000** | 0,980 | **1,000** |
| Pertanyaan Parafrase (MRR) | 0,203 | 0,273 | **0,525** | 0,381 | 0,486 |
| Ayat Al-Qur'an (MRR) | 0,066 | 0,070 | **0,141** | 0,122 | 0,131 |
| Hadis Semua (MRR) | 0,055 | 0,055 | 0,069 | **0,073** | 0,070 |
| Hadis Terverifikasi (MRR) | 0,055 | 0,056 | 0,075 | **0,079** | 0,078 |

**Retriever Terpilih:** **`Dense (nomic-embed-text-v2-moe)`** — meraih MRR tertinggi pada soal asli (`1,000`), soal parafrase (`0,525`, F1@5 `0,213`), dan ayat (`0,141`), serta ~17× lebih cepat dibanding `Rerank`.

### 2. Evaluasi 5 Model LLM Generator (`notebooks/04_evaluasi_llm.ipynb`)

Kelima LLM open-weight diuji pada **25 soal parafrase (`Q26`–`Q50`)** dengan konteks identik (top-3 IslamQA, top-3 Al-Qur'an, top-3 Hadis) dari retriever terbaik `Dense`.

| Peringkat | Model | Lab | Composite Score | Citation Precision | Citation Rate | Halusinasi | Context Faithfulness | Answer Similarity | ROUGE-L F1 | Latensi |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **#1** | **`gemma3:4b`** | **Google DeepMind** | **0,7416** | **0,9956** | **1,00** | **0,04** | 0,7489 | 0,6798 | 0,1550 | 5,02 dtk |
| #2 | `llama3.2:3b` | Meta AI | 0,7387 | 0,9800 | 1,00 | 0,08 | 0,7531 | 0,6678 | 0,1808 | 4,14 dtk |
| #3 | `granite3.3:2b` | IBM Research | 0,7291 | 0,9776 | 0,96 | 0,16 | 0,7412 | 0,6740 | 0,1538 | 4,47 dtk |
| #4 | `phi3.5:3.8b` | Microsoft | 0,7250 | 0,9740 | 1,00 | 0,20 | 0,7253 | 0,6559 | 0,1585 | 7,81 dtk |
| #5 | `qwen2.5:3b` | Alibaba Cloud | 0,7196 | 0,9182 | 0,96 | 1,44 | 0,7569 | 0,6823 | 0,1745 | 3,70 dtk |

**LLM Terpilih:** **`gemma3:4b` (Gemma 3 4B Instruct)** — meraih `Composite Score` tertinggi (`0,7416`), validitas sitasi terbaik (`99,56%`) dengan tingkat halusinasi sitasi terendah (`0,04`/soal), dan cakupan sitasi `100%`.

---

## Struktur Proyek

```
├── data/                    # Corpus & ground truth (islamqa, quran, hadith, qrels_*)
├── embeddings/              # Matriks embedding 768-dim (nomic-embed-text-v2-moe)
├── islamqa_rag/             # Paket retrieval & RAG modular (config, data, retrievers, generator, pipeline)
├── web/                     # Aplikasi Web Produksi (FastAPI + Stitch Editorial UI)
│   ├── server.py            # Backend API (/api/meta, /api/search, /api/rag/stream)
│   └── static/              # index.html, styles.css, app.js
├── scripts/                 # Skrip benchmark 5x5 & pembangkit notebook 04
├── notebooks/               # Notebook 01–04 (corpus, BM25+RAG, 5 retriever, 5 LLM)
├── outputs/                 # Hasil evaluasi CSV, grafik PNG, dan selected_models.json
├── run_web.bat              # Launcher sekali klik untuk Windows
└── app_streamlit_legacy.py  # UI Streamlit versi awal (arsip)
```

---

## Cara Menjalankan Website AL-MIZAN

### Opsi 1 — Sekali Klik (Windows)
Jalankan **`run_web.bat`** — skrip akan memastikan layanan Ollama aktif, menyalakan server FastAPI di `http://127.0.0.1:8000`, dan membuka halaman di browser.

### Opsi 2 — Manual via Terminal
1. Pastikan **Ollama** berjalan dan model terpasang:
   ```powershell
   ollama pull nomic-embed-text-v2-moe
   ollama pull gemma3:4b
   ```
2. Jalankan server FastAPI:
   ```powershell
   python -m uvicorn web.server:app --host 127.0.0.1 --port 8000
   ```
3. Buka **`http://127.0.0.1:8000`** di browser.

---

> **Catatan Etika:** Ringkasan AI pada website ini disusun otomatis semata-mata dari sumber Al-Qur'an, hadis, dan tanya-jawab rujukan yang ditemukan, sehingga **bukan merupakan fatwa mandiri**. Selalu rujuk ulama atau ustadz yang kompeten untuk persoalan keagamaan spesifik.
