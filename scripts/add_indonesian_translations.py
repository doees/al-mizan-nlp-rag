"""Menambahkan kolom `text_id` (terjemahan Bahasa Indonesia resmi) ke data/quran.csv dan data/hadith.csv.

Sumber:
- Al-Qur'an: api.alquran.cloud/v1/quran/id.indonesian (Kemenag RI, 6.236 ayat)
- Hadis    : cdn.jsdelivr.net/gh/fawazahmed0/hadith-api@1/editions/ind-{book}.min.json

Kolom `doc_id`, urutan baris, dan `text_en` dipertahankan 100% agar tetap sinkron dengan embeddings/*.npy.
"""

import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
BOOKS = ["bukhari", "tirmidhi", "abudawud", "nasai", "ibnmajah"]


def fetch_json(url: str, timeout: int = 30) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "AL-MIZAN-NLP/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def update_quran() -> None:
    print("Mengunduh Al-Qur'an id.indonesian dari api.alquran.cloud ...")
    data = fetch_json("https://api.alquran.cloud/v1/quran/id.indonesian", timeout=45)["data"]
    mapping: dict[str, str] = {}
    for surah in data["surahs"]:
        s_num = int(surah["number"])
        for ayah in surah["ayahs"]:
            a_num = int(ayah["numberInSurah"])
            mapping[f"{s_num}:{a_num}"] = str(ayah["text"]).replace("\ufeff", "").strip()

    quran_path = DATA_DIR / "quran.csv"
    df = pd.read_csv(quran_path)
    assert len(df) == 6236, f"Expected 6236 rows, got {len(df)}"
    df["text_id"] = df["doc_id"].astype(str).map(mapping).fillna("")
    covered = int((df["text_id"].str.len() > 0).sum())
    cols = ["doc_id", "surah", "ayah", "surah_name", "text_ar", "text_en", "text_id"]
    df = df[cols]
    df.to_csv(quran_path, index=False)
    print(f"quran.csv diperbarui: {covered}/{len(df)} ayat memiliki text_id.")


def update_hadith() -> None:
    hadith_path = DATA_DIR / "hadith.csv"
    df = pd.read_csv(hadith_path)
    n_orig = len(df)

    mapping: dict[tuple[str, int], str] = {}
    for book in BOOKS:
        url = f"https://cdn.jsdelivr.net/gh/fawazahmed0/hadith-api@1/editions/ind-{book}.min.json"
        print(f"Mengunduh ind-{book}.min.json ...")
        data = fetch_json(url, timeout=60)
        grouped: dict[int, list[str]] = {}
        for h in data.get("hadiths", []):
            num = int(float(h["hadithnumber"]))
            txt = str(h.get("text") or "").strip()
            if txt:
                grouped.setdefault(num, []).append(txt)
        for num, parts in grouped.items():
            mapping[(book, num)] = "\n".join(parts)
        print(f"  {book:<10}: {len(grouped):,} nomor hadis Indonesia")

    df["text_id"] = [
        mapping.get((str(b), int(n)), "")
        for b, n in zip(df["book"], df["number"])
    ]
    assert len(df) == n_orig
    covered = int((df["text_id"].str.len() > 0).sum())
    cols = ["doc_id", "book", "number", "grade", "text_ar", "text_en", "text_id"]
    df = df[cols]
    df.to_csv(hadith_path, index=False)
    print(f"hadith.csv diperbarui: {covered}/{len(df)} hadis memiliki text_id.")


if __name__ == "__main__":
    update_quran()
    update_hadith()
    print("Selesai menambahkan terjemahan Bahasa Indonesia!")
