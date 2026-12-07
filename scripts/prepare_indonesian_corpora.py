"""Pembersihan, pengayaan metadata, dan logging statistik 3 korpus Bahasa Indonesia:
1. IslamQA ID (data/islamqa.csv)
2. Al-Qur'an ID (data/quran.csv)
3. Hadis ID (data/hadith.csv)

Menghasilkan CSV bersih 100% Bahasa Indonesia (tanpa text_en) dan memperbarui
outputs/data_collection_stats.json untuk tabel Material & EDA di laporan.
"""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"
STATS_PATH = OUTPUTS_DIR / "data_collection_stats.json"

QURAN_API_URL = "https://api.alquran.cloud/v1/quran/id.indonesian"

INDONESIAN_BOOK_LABELS = {
    "bukhari": "Sahih al-Bukhari",
    "nasai": "Sunan an-Nasa'i",
    "abudawud": "Sunan Abu Dawud",
    "ibnmajah": "Sunan Ibnu Majah",
    "tirmidhi": "Jami' at-Tirmidzi",
}


def word_stats(series: pd.Series) -> dict:
    lengths = series.fillna("").astype(str).apply(lambda s: len(s.split())).to_numpy()
    if len(lengths) == 0:
        return {"count": 0, "mean_words": 0, "median_words": 0, "min_words": 0, "max_words": 0, "p95_words": 0}
    vocab = set()
    for text in series.fillna("").astype(str):
        vocab.update(re.findall(r"[a-z0-9]+", text.lower()))
    return {
        "count": int(len(lengths)),
        "vocab_size": int(len(vocab)),
        "mean_words": round(float(np.mean(lengths)), 2),
        "median_words": round(float(np.median(lengths)), 2),
        "min_words": int(np.min(lengths)),
        "max_words": int(np.max(lengths)),
        "p95_words": round(float(np.percentile(lengths, 95)), 2),
    }


def load_stats() -> dict:
    if STATS_PATH.exists():
        try:
            return json.loads(STATS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_stats(stats: dict) -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    STATS_PATH.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")


def prepare_quran() -> dict:
    quran_path = DATA_DIR / "quran.csv"
    df = pd.read_csv(quran_path, dtype={"doc_id": str})
    df["surah"] = df["surah"].astype(int)
    df["ayah"] = df["ayah"].astype(int)

    print(f"[Quran] Memuat {len(df)} ayat dari {quran_path.name}; mengambil metadata dari {QURAN_API_URL} ...")
    req = urllib.request.Request(QURAN_API_URL, headers={"User-Agent": "AlMizanNLPResearch/2.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        api_data = json.loads(resp.read().decode("utf-8"))

    surahs = api_data["data"]["surahs"]
    meta_map: dict[tuple[int, int], tuple[str, int, str]] = {}
    for s in surahs:
        s_num = int(s["number"])
        rev_raw = str(s.get("revelationType", "")).strip().lower()
        rev_id = "Makkiyah" if rev_raw == "meccan" else ("Madaniyah" if rev_raw == "medinan" else rev_raw.title())
        s_name = str(s.get("englishName", "")).strip()
        for a in s.get("ayahs", []):
            a_num = int(a["numberInSurah"])
            juz = int(a.get("juz", 1))
            meta_map[(s_num, a_num)] = (rev_id, juz, s_name)

    rev_types = []
    juz_list = []
    for _, row in df.iterrows():
        key = (int(row["surah"]), int(row["ayah"]))
        rev, juz, _ = meta_map.get(key, ("Tidak Diketahui", 1, ""))
        rev_types.append(rev)
        juz_list.append(juz)

    df["revelation_type"] = rev_types
    df["juz"] = juz_list
    df["text_ar"] = df["text_ar"].fillna("").astype(str).str.strip()
    df["text_id"] = df["text_id"].fillna("").astype(str).str.strip()

    assert len(df) == 6236, f"Expected 6236 verses, got {len(df)}"
    assert (df["text_ar"] != "").all(), "Ada ayat tanpa text_ar"
    assert (df["text_id"] != "").all(), "Ada ayat tanpa text_id"

    cols = ["doc_id", "surah", "ayah", "surah_name", "revelation_type", "juz", "text_ar", "text_id"]
    df = df[cols].copy()
    df.to_csv(quran_path, index=False, encoding="utf-8")

    rev_counts = df["revelation_type"].value_counts().to_dict()
    juz_counts = {str(k): int(v) for k, v in df["juz"].value_counts().sort_index().items()}
    return {
        "source": "Al-Qur'an Digital Kemenag RI via AlQuran Cloud API (id.indonesian + quran-uthmani)",
        "raw_verses": 6236,
        "dropped_verses": 0,
        "clean_verses": int(len(df)),
        "total_surah": int(df["surah"].nunique()),
        "total_juz": int(df["juz"].nunique()),
        "revelation_distribution": {str(k): int(v) for k, v in rev_counts.items()},
        "juz_distribution": juz_counts,
        "text_id_stats": word_stats(df["text_id"]),
    }


def classify_grade(book: str, raw_grade: str | float) -> str:
    if pd.isna(raw_grade) or not str(raw_grade).strip():
        return "Sahih" if str(book).strip().lower() == "bukhari" else "Tidak Diketahui"
    g = str(raw_grade).lower()
    # Check Al-Albani / consensus labels
    if "maudu" in g or "fabricated" in g:
        return "Maudu"
    has_sahih = "sahih" in g
    has_hasan = "hasan" in g
    has_daif = "daif" in g or "weak" in g
    if "hasan sahih" in g or (has_sahih and has_hasan and not has_daif):
        return "Hasan Sahih" if "hasan sahih" in g else "Sahih"
    if has_sahih and not has_daif:
        return "Sahih"
    if has_hasan and not has_daif:
        return "Hasan"
    if has_daif:
        return "Daif"
    return "Tidak Diketahui"


def prepare_hadith(existing_hadith_stats: dict | None = None) -> dict:
    hadith_path = DATA_DIR / "hadith.csv"
    df = pd.read_csv(hadith_path, dtype={"doc_id": str, "book": str})
    df["number"] = pd.to_numeric(df["number"], errors="coerce").fillna(0).astype(int)

    # Preserve original raw baseline counts if re-running after filtering
    is_raw = "text_en" in df.columns or len(df) > 25000
    if is_raw:
        raw_total = int(len(df))
        raw_by_book = {str(k): int(v) for k, v in df["book"].value_counts().items()}
    elif existing_hadith_stats and "raw_by_book" in existing_hadith_stats:
        raw_total = int(existing_hadith_stats["raw_hadiths"])
        raw_by_book = existing_hadith_stats["raw_by_book"]
    else:
        raw_total = int(len(df))
        raw_by_book = {str(k): int(v) for k, v in df["book"].value_counts().items()}

    text_id_clean = df["text_id"].fillna("").astype(str).str.strip()
    mask_valid_id = text_id_clean.str.len() >= 10
    df_valid = df[mask_valid_id].copy()
    dropped_no_id_current = int((~mask_valid_id).sum())

    before_dedup = len(df_valid)
    df_valid = df_valid.drop_duplicates(subset=["doc_id"]).copy()
    dropped_dup = int(before_dedup - len(df_valid))

    df_valid["text_ar"] = df_valid["text_ar"].fillna("").astype(str).str.strip()
    df_valid["text_id"] = df_valid["text_id"].fillna("").astype(str).str.strip()
    df_valid["grade_raw"] = df_valid["grade"].fillna("").astype(str)
    df_valid["grade"] = [classify_grade(b, g) for b, g in zip(df_valid["book"], df_valid["grade_raw"])]

    cols = ["doc_id", "book", "number", "grade", "text_ar", "text_id"]
    df_valid = df_valid[cols].copy()
    df_valid.to_csv(hadith_path, index=False, encoding="utf-8")

    clean_by_book = {str(k): int(v) for k, v in df_valid["book"].value_counts().items()}
    book_breakdown = []
    for book_key in ["bukhari", "nasai", "abudawud", "ibnmajah", "tirmidhi"]:
        raw_n = raw_by_book.get(book_key, clean_by_book.get(book_key, 0))
        clean_n = clean_by_book.get(book_key, 0)
        book_breakdown.append({
            "book_key": book_key,
            "book_name": INDONESIAN_BOOK_LABELS.get(book_key, book_key),
            "raw_count": int(raw_n),
            "dropped_no_id": int(max(0, raw_n - clean_n)),
            "clean_count": int(clean_n),
        })

    grade_counts = {str(k): int(v) for k, v in df_valid["grade"].value_counts().items()}
    dropped_total = int(raw_total - len(df_valid))

    return {
        "source": "5 Kitab Hadis Utama (fawazahmed0/hadith-api edisi Bahasa Indonesia: ind-*) + Teks Arab",
        "raw_hadiths": int(raw_total),
        "dropped_no_indonesian_or_dup": int(dropped_total if not is_raw else dropped_no_id_current + dropped_dup),
        "clean_hadiths": int(len(df_valid)),
        "raw_by_book": raw_by_book,
        "clean_by_book": clean_by_book,
        "book_breakdown": book_breakdown,
        "grade_distribution": grade_counts,
        "text_id_stats": word_stats(df_valid["text_id"]),
    }


def enrich_islamqa_stats(existing_islamqa_stats: dict | None = None) -> dict:
    islamqa_path = DATA_DIR / "islamqa.csv"
    df = pd.read_csv(islamqa_path, dtype={"doc_id": str})
    info = dict(existing_islamqa_stats or {})
    info["clean_documents"] = int(len(df))
    cat_counts = df["kategori"].fillna("Lainnya").value_counts().to_dict()
    info["categories_count"] = int(len(cat_counts))
    info["category_distribution"] = {str(k): int(v) for k, v in cat_counts.items()}
    info["judul_stats"] = word_stats(df["judul"])
    info["pertanyaan_stats"] = word_stats(df["pertanyaan"])
    info["jawaban_stats"] = word_stats(df["jawaban"])
    info["search_text_stats"] = word_stats(df["judul"].fillna("") + ". " + df["pertanyaan"].fillna(""))
    return info


def main() -> None:
    stats = load_stats()
    stats["quran"] = prepare_quran()
    stats["hadith"] = prepare_hadith(stats.get("hadith"))
    if (DATA_DIR / "islamqa.csv").exists():
        stats["islamqa"] = enrich_islamqa_stats(stats.get("islamqa"))

    total_clean = (
        stats.get("islamqa", {}).get("clean_documents", 0)
        + stats["quran"]["clean_verses"]
        + stats["hadith"]["clean_hadiths"]
    )
    stats["summary"] = {
        "total_clean_documents": int(total_clean),
        "islamqa_clean": int(stats.get("islamqa", {}).get("clean_documents", 0)),
        "quran_clean": int(stats["quran"]["clean_verses"]),
        "hadith_clean": int(stats["hadith"]["clean_hadiths"]),
    }
    save_stats(stats)
    print("\n=== Statistik 3 Korpus Bahasa Indonesia Selesai ===")
    print(json.dumps(stats["summary"], indent=2, ensure_ascii=False))
    print(json.dumps(stats["hadith"]["book_breakdown"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
