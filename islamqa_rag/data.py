"""Memuat 3 korpus 100% Bahasa Indonesia (data/*.csv)."""
import pandas as pd

from .config import DATA_DIR


def load_corpora():
    """Mengembalikan dict: nama korpus -> DataFrame (index = doc_id).

    Kolom `search_text` berisi teks Bahasa Indonesia yang diindeks oleh retriever:
    - islamqa : judul + pertanyaan
    - quran   : terjemahan resmi Kemenag RI (text_id)
    - hadith  : terjemahan Bahasa Indonesia (text_id)
    """
    islamqa = pd.read_csv(DATA_DIR / "islamqa.csv", dtype={"doc_id": str})
    quran = pd.read_csv(DATA_DIR / "quran.csv", dtype={"doc_id": str})
    hadith = pd.read_csv(DATA_DIR / "hadith.csv", dtype={"doc_id": str})

    islamqa["judul"] = islamqa["judul"].fillna("").astype(str)
    islamqa["pertanyaan"] = islamqa["pertanyaan"].fillna("").astype(str)
    islamqa["jawaban"] = islamqa["jawaban"].fillna("").astype(str)
    islamqa["search_text"] = (islamqa["judul"] + ". " + islamqa["pertanyaan"]).str.strip()

    quran["text_id"] = quran["text_id"].fillna("").astype(str)
    quran["search_text"] = quran["text_id"]

    hadith["text_id"] = hadith["text_id"].fillna("").astype(str)
    hadith["search_text"] = hadith["text_id"]

    return {
        "islamqa": islamqa.set_index("doc_id", drop=False),
        "quran": quran.set_index("doc_id", drop=False),
        "hadith": hadith.set_index("doc_id", drop=False),
    }
