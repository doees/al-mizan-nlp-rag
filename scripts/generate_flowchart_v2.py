"""Membuat diagram alur (flowchart) metodologi penelitian AL-MIZAN v2
dimulai dari pengumpulan data (scraping & API) hingga implementasi sistem web.
Menghasilkan outputs/flowchart_metodologi_v2.png (300 DPI).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "outputs" / "flowchart_metodologi_v2.png"


def draw_box(ax, x, y, w, h, title, subtitle, bg="#ffffff", edge="#0f766e", title_color="#0f172a"):
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.025",
        facecolor=bg,
        edgecolor=edge,
        linewidth=1.8,
    )
    ax.add_patch(patch)
    ax.text(x, y + h * 0.19, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=title_color)
    ax.text(x, y - h * 0.16, subtitle, ha="center", va="center", fontsize=8.6, color="#334155", linespacing=1.35)


def draw_arrow(ax, x1, y1, x2, y2, color="#475569"):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.5", color=color, lw=1.7),
    )


def main() -> None:
    fig, ax = plt.subplots(figsize=(11, 13.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 15.2)
    ax.axis("off")

    ax.text(
        5.0,
        14.75,
        "Diagram Alur Metodologi Penelitian AL-MIZAN v2 (100% Bahasa Indonesia)",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color="#07141a",
    )

    # Tahap 1: 3 Kotak Pengumpulan Data paralel
    ax.text(5.0, 14.22, "TAHAP 1 — PENGUMPULAN DATA MULTI-SUMBER", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#0f766e")
    draw_box(
        ax, 1.85, 13.25, 2.8, 1.35,
        "Scraping IslamQA ID",
        "Sitemap islamqa.info/id (5.970 URL)\nJSON-LD QAPage + 11 Kategori",
        bg="#eef8f3", edge="#0f766e",
    )
    draw_box(
        ax, 5.0, 13.25, 2.8, 1.35,
        "API Al-Qur'an Kemenag RI",
        "api.alquran.cloud (id.indonesian)\n6.236 Ayat + Arab Uthmani & Juz",
        bg="#eff4fd", edge="#0284c7",
    )
    draw_box(
        ax, 8.15, 13.25, 2.8, 1.35,
        "API Hadis 5 Kitab ID",
        "fawazahmed0/hadith-api (ind-*)\n26.725 Entri Mentah (5 Kitab)",
        bg="#fcf7ec", edge="#ca8a04",
    )

    # Arrows Stage 1 -> Stage 2
    draw_arrow(ax, 1.85, 12.55, 4.1, 11.88)
    draw_arrow(ax, 5.0, 12.55, 5.0, 11.88)
    draw_arrow(ax, 8.15, 12.55, 5.9, 11.88)

    # Tahap 2: Filtering & Pembersihan
    draw_box(
        ax, 5.0, 11.15, 8.6, 1.32,
        "TAHAP 2 — FILTERING & PEMBERSIHAN KORPUS BAHASA INDONESIA",
        "• Hapus 2 artikel IslamQA kosong/pendek -> 5.968 bersih   |   • Validasi 6.236 ayat Makkiyah/Madaniyah\n"
        "• Hapus 2.404 hadis tanpa teks terjemahan Indonesia -> 24.321 bersih   |   Total: 36.525 dokumen",
        bg="#ffffff", edge="#0f766e",
    )
    draw_arrow(ax, 5.0, 10.46, 5.0, 9.85)

    # Tahap 3: Ground Truth & EDA
    draw_box(
        ax, 5.0, 9.15, 8.6, 1.30,
        "TAHAP 3 — KONSTRUKSI GROUND TRUTH (QRELS) & ANALISIS EKSPLORASI (EDA)",
        "• 60 Soal Uji Tanya-Jawab (30 Asli + 30 Parafrase Alami Indonesia pada 11 kategori)\n"
        "• 5.295 Pasangan Ayat Al-Qur'an (peta 114 surah ID)  &  2.676 Pasangan Hadis Terverifikasi (Sastrawi)",
        bg="#f8fafc", edge="#334155",
    )
    draw_arrow(ax, 5.0, 8.48, 5.0, 7.88)

    # Tahap 4: Preprocessing & 12 Metode Retrieval
    draw_box(
        ax, 5.0, 7.05, 8.6, 1.55,
        "TAHAP 4 — PREPROCESSING INDONESIA (SASTRAWI) & 12 METODE RETRIEVAL",
        "• Case folding, tokenisasi, stopword ID, & stemming Sastrawi ter-cache untuk metode berbasis kata\n"
        "• 4 Kategori × 3 Metode: (1) Leksikal [TF-IDF, BM25, BM25+], (2) Distributional/Neural Sparse\n"
        "  [Word2Vec, Doc2Vec, SPLADE], (3) Dense [E5-Small, Nomic-v2, BGE-M3], (4) Hybrid & Rerank",
        bg="#eef8f3", edge="#0f766e",
    )
    draw_arrow(ax, 5.0, 6.25, 5.0, 5.65)

    # Tahap 5: Evaluasi 3 Dataset & Improving
    draw_box(
        ax, 5.0, 4.92, 8.6, 1.38,
        "TAHAP 5 — EVALUASI TERPISAH PADA 3 DATASET & ANALISIS IMPROVING",
        "Ukur Recall@5/10, MRR@10, nDCG@10, MAP@10 & Latensi per Dataset + Contoh Hasil Benar/Salah\n"
        "Pilih Pemenang Tunggal (Nomic-Embed-v2-MoE, Comp. 0,3543) & Improving Multi-View MV1 (0,3817)",
        bg="#fcf7ec", edge="#ca8a04",
    )
    draw_arrow(ax, 5.0, 4.21, 5.0, 3.60)

    # Tahap 6: Evaluasi 5 Model LLM
    draw_box(
        ax, 5.0, 2.90, 8.6, 1.32,
        "TAHAP 6 — BENCHMARK 5 MODEL LLM LOKAL PADA KONTEKS BAHASA INDONESIA",
        "Konteks identik Top-3 (IslamQA + Al-Qur'an + Hadis) pada 30 soal parafrase -> Evaluasi Gemma 3 4B,\n"
        "Qwen 2.5 3B, Granite 3.3 2B, Phi-3.5 3.8B, Llama 3.2 3B -> Pilih Gemma 3 4B (Comp. 0,7299)",
        bg="#eff4fd", edge="#0284c7",
    )
    draw_arrow(ax, 5.0, 2.22, 5.0, 1.62)

    # Tahap 7: Implementasi Web RAG
    draw_box(
        ax, 5.0, 0.92, 8.6, 1.28,
        "TAHAP 7 — IMPLEMENTASI SISTEM WEB AL-MIZAN v2 (FASTAPI + STREAMING RAG)",
        "Integrasi Nomic-Embed-v2-MoE + Gemma 3 4B pada 36.525 dokumen Bahasa Indonesia,\n"
        "verifikasi sitasi otomatis [QA/QS/Hadis], browser 3 pustaka, dan panel evaluasi 12×5",
        bg="#07141a", edge="#d4af6a", title_color="#f2d791",
    )
    # Fix text color inside dark box by redrawing subtitle in light slate
    for txt in ax.texts[-1:]:
        txt.set_color("#e2e8f0")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Flowchart disimpan ke {OUT_PATH}")


if __name__ == "__main__":
    main()
