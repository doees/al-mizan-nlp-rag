"""Membuat diagram alur (flowchart) penelitian standar akademik hitam-putih (ISO/ANSI):
- Oval / Terminator: Mulai & Selesai
- Jajar Genjang (Parallelogram): Input / Output Data
- Belah Ketupat (Diamond): Keputusan / Filtering
- Silinder (Database): Penyimpanan Korpus & Ground Truth
- Persegi Panjang (Rectangle): Proses
- Kotak Putus-Putus: Pengelompokan 12 Metode Retrieval

100% Hitam-Putih (#000000 garis & teks di atas latar putih #FFFFFF), tanpa warna/ikon AI.
Output: outputs/flowchart_metodologi_v2.png (300 DPI).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "outputs" / "flowchart_metodologi_v2.png"

LW = 1.25


def draw_terminator(ax, cx, cy, w, h, text, fontsize=9.5):
    """Simbol Terminator (kapsul/oval) untuk Start & End."""
    patch = FancyBboxPatch(
        (cx - w / 2, cy - h / 2),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={h / 2}",
        facecolor="white",
        edgecolor="black",
        linewidth=LW,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize, color="black", zorder=4)


def draw_rect(ax, cx, cy, w, h, text, fontsize=8.7, bold=False):
    """Simbol Proses (persegi panjang sudut tajam)."""
    patch = Rectangle(
        (cx - w / 2, cy - h / 2),
        w,
        h,
        facecolor="white",
        edgecolor="black",
        linewidth=LW,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        cx,
        cy,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color="black",
        linespacing=1.25,
        zorder=4,
    )


def draw_parallelogram(ax, cx, cy, w, h, text, skew=0.22, fontsize=8.6):
    """Simbol Input/Output Data (jajar genjang)."""
    dx = skew * h
    pts = [
        (cx - w / 2 + dx, cy + h / 2),
        (cx + w / 2 + dx, cy + h / 2),
        (cx + w / 2 - dx, cy - h / 2),
        (cx - w / 2 - dx, cy - h / 2),
    ]
    patch = Polygon(pts, closed=True, facecolor="white", edgecolor="black", linewidth=LW, zorder=3)
    ax.add_patch(patch)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize, color="black", linespacing=1.25, zorder=4)


def draw_diamond(ax, cx, cy, w, h, text, fontsize=8.5):
    """Simbol Keputusan / Decision (belah ketupat)."""
    pts = [
        (cx, cy + h / 2),
        (cx + w / 2, cy),
        (cx, cy - h / 2),
        (cx - w / 2, cy),
    ]
    patch = Polygon(pts, closed=True, facecolor="white", edgecolor="black", linewidth=LW, zorder=3)
    ax.add_patch(patch)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize, color="black", linespacing=1.2, zorder=4)


def draw_cylinder(ax, cx, cy, w, h, text, fontsize=8.2):
    """Simbol Penyimpanan Data / Database (silinder hitam-putih)."""
    ry = 0.13 * h
    body_h = h - 2 * ry
    y_bot = cy - body_h / 2
    y_top = cy + body_h / 2

    # Badan putih untuk menutup garis belakang
    rect = Rectangle((cx - w / 2, y_bot), w, body_h, facecolor="white", edgecolor="none", zorder=3)
    ax.add_patch(rect)
    bot_ell = Ellipse((cx, y_bot), w, 2 * ry, facecolor="white", edgecolor="black", linewidth=LW, zorder=3)
    ax.add_patch(bot_ell)
    # Tutup setengah atas elips bawah dengan kotak putih lalu gambar garis samping
    cover = Rectangle((cx - w / 2 + 0.01, y_bot), w - 0.02, ry + 0.02, facecolor="white", edgecolor="none", zorder=3.1)
    ax.add_patch(cover)
    ax.plot([cx - w / 2, cx - w / 2], [y_bot, y_top], color="black", lw=LW, zorder=3.2)
    ax.plot([cx + w / 2, cx + w / 2], [y_bot, y_top], color="black", lw=LW, zorder=3.2)
    top_ell = Ellipse((cx, y_top), w, 2 * ry, facecolor="white", edgecolor="black", linewidth=LW, zorder=3.3)
    ax.add_patch(top_ell)

    ax.text(cx, cy - 0.06 * h, text, ha="center", va="center", fontsize=fontsize, color="black", linespacing=1.2, zorder=4)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.24,head_length=0.38", color="black", lw=1.1, shrinkA=0, shrinkB=0),
        zorder=2,
    )


def poly_arrow(ax, pts: list[tuple[float, float]]):
    for i in range(len(pts) - 2):
        ax.plot([pts[i][0], pts[i + 1][0]], [pts[i][1], pts[i + 1][1]], color="black", lw=1.1, zorder=2)
    arrow(ax, pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1])


def main() -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Calibri", "Arial", "DejaVu Sans"]})
    fig, ax = plt.subplots(figsize=(8.8, 12.6))
    ax.set_xlim(0, 10.15)
    ax.set_ylim(0, 16.4)
    ax.axis("off")

    cx = 4.35  # Sumbu utama vertikal kiri-tengah; kolom kanan untuk cabang filtering/database/evaluasi

    # 1. Start
    draw_terminator(ax, cx, 15.85, 2.0, 0.58, "Start")
    arrow(ax, cx, 15.56, cx, 15.10)

    # 2. Pengumpulan Data (Input/Scraping & API)
    draw_parallelogram(
        ax,
        cx,
        14.45,
        5.5,
        1.30,
        "Pengumpulan Data Daring:\n"
        "• Scraping Sitemap islamqa.info/id (5.970 URL)\n"
        "• API Al-Qur'an Kemenag RI (6.236 ayat)\n"
        "• API Hadis 5 Kitab (26.725 entri)",
    )
    arrow(ax, cx, 13.80, cx, 13.32)

    # 3. Decision: Filtering Bahasa Indonesia
    draw_diamond(ax, cx, 12.55, 4.3, 1.54, "Teks Bahasa Indonesia\nLengkap & Valid?")
    # Cabang Tidak -> Kanan (Buang dokumen)
    arrow(ax, cx + 2.15, 12.55, 7.25, 12.55)
    ax.text(6.78, 12.73, "Tidak", ha="center", va="bottom", fontsize=8.3)
    draw_rect(ax, 8.48, 12.55, 2.45, 0.96, "Dibuang / Difilter\n(2 IslamQA & 2.404 Hadis)", fontsize=8.0)

    # Cabang Ya -> Bawah
    arrow(ax, cx, 11.78, cx, 11.24)
    ax.text(cx + 0.25, 11.52, "Ya", ha="left", va="center", fontsize=8.3)

    # 4. Pembentukan Korpus & Ground Truth + Silinder Qrels (atas) & Korpus (bawah) tanpa garis bersilangan
    draw_rect(
        ax,
        cx,
        10.64,
        4.8,
        1.20,
        "Penyusunan Korpus Bersih & Ekstraksi Sitasi\n"
        "(Regex Ayat/Hadis + Verifikasi Stem Sastrawi)",
    )
    arrow(ax, cx + 2.40, 10.85, 7.35, 10.85)
    draw_cylinder(ax, 8.50, 10.85, 2.30, 1.18, "Ground Truth\n(60 Soal, 5.295 Ayat,\n2.676 Hadis)")

    poly_arrow(ax, [(cx + 2.40, 10.35), (7.00, 10.35), (7.00, 9.42), (7.35, 9.42)])
    draw_cylinder(ax, 8.50, 9.42, 2.30, 1.18, "Korpus Bersih ID\n(36.525 Dokumen)")

    arrow(ax, cx, 10.04, cx, 9.54)

    # 5. Input Query Pengguna / Query Uji
    draw_parallelogram(ax, cx, 9.06, 4.3, 0.96, "Query Pengguna / Query Uji\n(Bahasa Indonesia)")
    arrow(ax, cx, 8.58, cx, 8.12)

    # 6. Preprocessing
    draw_rect(
        ax,
        cx,
        7.52,
        5.0,
        1.20,
        "Preprocessing Teks:\n"
        "• Case folding, stopword ID, & stemming Sastrawi\n"
        "  (Leksikal & Distributional)\n"
        "• Teks utuh + prefix instruksi (Dense, SPLADE, Rerank)",
        fontsize=8.2,
    )
    # Panah dari Korpus Bersih ke Preprocessing (tanpa persilangan)
    poly_arrow(ax, [(8.50, 8.83), (8.50, 7.52), (cx + 2.50, 7.52)])
    arrow(ax, cx, 6.92, cx, 6.46)

    # 7. Kotak Putus-Putus: 12 Metode Retrieval + Improving
    grp = Rectangle((1.15, 3.56), 6.40, 2.90, facecolor="none", edgecolor="black", linewidth=1.05, linestyle="--", zorder=1)
    ax.add_patch(grp)
    ax.text(
        4.35,
        6.26,
        "Perbandingan 12 Metode Retrieval & Improving (Korpus Sama)",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
    )

    # Kolom kiri (9 metode dasar dalam 3 kelompok)
    ax.text(2.65, 5.93, " metode tunggal (3×3)", ha="center", va="center", fontsize=8.0, style="italic")
    draw_rect(ax, 2.65, 5.45, 2.65, 0.64, "Leksikal:\nTF-IDF, BM25, BM25+", fontsize=8.0)
    draw_rect(ax, 2.65, 4.68, 2.65, 0.64, "Distributional & Sparse:\nWord2Vec, Doc2Vec, SPLADE", fontsize=7.9)
    draw_rect(ax, 2.65, 3.92, 2.65, 0.64, "Dense Bi-Encoder:\nE5-Small, Nomic-v2, BGE-M3", fontsize=7.9)

    # Kolom kanan dalam grup (metode gabungan, rerank, & improving)
    ax.text(5.95, 5.93, " metode gabungan", ha="center", va="center", fontsize=8.0, style="italic")
    draw_rect(ax, 5.95, 5.42, 2.70, 0.70, "Hybrid RRF &\nWeighted 3-Way Hybrid", fontsize=8.0)
    draw_rect(ax, 5.95, 4.62, 2.70, 0.62, "Cross-Encoder Rerank\n(mmarco-MiniLM)", fontsize=7.9)
    draw_rect(ax, 5.95, 3.88, 2.70, 0.60, "Improving: Multi-View\nEnsemble (MV1)", fontsize=7.9)

    # Panah antar-komponen di dalam kotak grup
    arrow(ax, 3.98, 5.45, 4.60, 5.45)
    arrow(ax, 3.98, 4.68, 4.60, 5.28)
    arrow(ax, 3.98, 3.92, 4.60, 5.12)
    arrow(ax, 5.95, 5.07, 5.95, 4.93)
    arrow(ax, 3.98, 3.88, 4.60, 3.88)

    arrow(ax, cx, 3.56, cx, 3.12)

    # 8. Output Top-K & Cabang Evaluasi IR di Kanan
    draw_parallelogram(ax, cx, 2.68, 4.1, 0.88, "Top-K Dokumen Teratas\nTiap Metode (K = 5 & 10)")
    arrow(ax, cx + 2.05, 2.68, 7.25, 2.68)
    draw_rect(ax, 8.50, 2.68, 2.45, 0.96, "Evaluasi P, R, F1-Score,\nMRR@10, nDCG@10", fontsize=8.1)
    # Panah dari Ground Truth silinder (kanan) turun ke atas kotak Evaluasi tanpa menyilang garis lain
    poly_arrow(ax, [(9.65, 10.85), (9.90, 10.85), (9.90, 3.46), (9.10, 3.46), (9.10, 3.16)])

    arrow(ax, cx, 2.24, cx, 1.80)

    # 9. Generasi Jawaban RAG 5 Model LLM
    draw_rect(
        ax,
        cx,
        1.32,
        5.1,
        0.96,
        "Generasi Jawaban RAG (5 LLM Lokal Ollama)\n& Verifikasi Sitasi [QA / QS / Hadis]",
        fontsize=8.3,
    )
    arrow(ax, cx, 0.84, cx, 0.48)

    # 10. Output Akhir + End di Kanan Bawah agar proporsional & padat
    draw_parallelogram(ax, cx, 0.06, 4.3, 0.80, "Jawaban Bersitasi & Web AL-MIZAN")
    arrow(ax, cx + 2.15, 0.06, 7.50, 0.06)
    draw_terminator(ax, 8.50, 0.06, 1.95, 0.56, "End")

    ax.set_ylim(-0.55, 16.35)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] Flowchart standar hitam-putih tersimpan ke: {OUT_PATH}")


if __name__ == "__main__":
    main()
