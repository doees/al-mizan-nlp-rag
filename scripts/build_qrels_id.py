"""Membangun Ground Truth 100% Bahasa Indonesia (data/qrels_*.csv):
1. data/qrels_quran.csv    : Ekstraksi sitasi ayat Al-Qur'an dari jawaban islamqa.info/id
2. data/qrels_hadith.csv   : Ekstraksi & verifikasi sitasi hadis 5 kitab dari jawaban islamqa.info/id
3. data/qrels_question.csv : 60 soal uji (30 asli + 30 parafrase alami Bahasa Indonesia)
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from islamqa_rag.config import DATA_DIR, OUTPUTS_DIR
from islamqa_rag.retrievers import preprocess

# 114 Nama Surah resmi (Indonesian & variasi transliterasi umum) -> nomor surah 1..114
SURAH_ALIASES: dict[int, list[str]] = {
    1: ["fatihah", "faatiha", "fatiha"],
    2: ["baqarah", "baqoroh", "baqra", "baqrah", "baqara"],
    3: ["aliimran", "aliimron", "aalimran", "alaimran", "imran", "imron", "aliemran"],
    4: ["nisa", "nisaa", "nissa"],
    5: ["maidah", "maaida", "maida", "maaidah"],
    6: ["anam", "anaam"],
    7: ["araf", "araaf"],
    8: ["anfal", "anfaal"],
    9: ["taubah", "tawbah", "tawba", "taubat"],
    10: ["yunus"],
    11: ["hud", "huud"],
    12: ["yusuf", "yusof"],
    13: ["rad", "raad"],
    14: ["ibrahim", "ibrohim"],
    15: ["hijr"],
    16: ["nahl", "nahal"],
    17: ["isra", "israa", "baniisrail"],
    18: ["kahfi", "kahf"],
    19: ["maryam", "mariam"],
    20: ["thaha", "taha", "toha"],
    21: ["anbiya", "anbiyaa"],
    22: ["hajj", "haji"],
    23: ["muminun", "mukminun", "muminuun"],
    24: ["nur", "nuur"],
    25: ["furqan", "furqon"],
    26: ["syuara", "shuara", "syuaraa"],
    27: ["naml"],
    28: ["qashash", "qasas", "qashas", "kasas"],
    29: ["ankabut", "ankabuut"],
    30: ["rum", "ruum"],
    31: ["luqman", "lukman", "loqman"],
    32: ["sajdah", "sajadah"],
    33: ["ahzab", "ahzaab"],
    34: ["saba", "sabaa"],
    35: ["fathir", "fatir"],
    36: ["yasin", "yaasin", "yaseen"],
    37: ["shaffat", "saffat", "saaffat"],
    38: ["shad", "sad", "saad"],
    39: ["zumar"],
    40: ["ghafir", "gafir", "mumin", "mukmin"],
    41: ["fushshilat", "fussilat", "fusilat", "fushilat"],
    42: ["syura", "shura", "syuura"],
    43: ["zukhruf"],
    44: ["dukhan", "dukhaan"],
    45: ["jatsiyah", "jasiyah", "jathiya"],
    46: ["ahqaf", "ahqof"],
    47: ["muhammad"],
    48: ["fath", "fatah"],
    49: ["hujurat", "hujuraat"],
    50: ["qaf", "qaaf", "qof"],
    51: ["dzariyat", "zariyat", "dzariyaat", "dhariyat"],
    52: ["thur", "tur", "tuur"],
    53: ["najm", "najam"],
    54: ["qamar", "qomar"],
    55: ["rahman", "rohmaan", "rahmaan"],
    56: ["waqiah", "waqiiah", "wakiah"],
    57: ["hadid", "hadiid"],
    58: ["mujadilah", "mujadalah", "mujaadilah"],
    59: ["hasyr", "hashr"],
    60: ["mumtahanah", "mumtahina"],
    61: ["shaff", "saf", "saff"],
    62: ["jumuah", "jumat", "jumah"],
    63: ["munafiqun", "munaafiqun", "munafikun"],
    64: ["taghabun", "tagabun"],
    65: ["thalaq", "talaq", "talak", "tholak"],
    66: ["tahrim", "tahriim"],
    67: ["mulk", "muluk"],
    68: ["qalam", "qolam"],
    69: ["haqqah", "haaqqah"],
    70: ["maarij", "maaarij"],
    71: ["nuh", "nuuh"],
    72: ["jinn", "jin"],
    73: ["muzzammil", "muzammil"],
    74: ["muddatsir", "muddatstsir", "mudatsir", "muddathir"],
    75: ["qiyamah", "qiyamat", "kiamat"],
    76: ["insan", "insaan", "dahr"],
    77: ["mursalat", "mursalaat"],
    78: ["naba", "nabaa"],
    79: ["naziat", "naaziat"],
    80: ["abasa"],
    81: ["takwir", "takwiir"],
    82: ["infithar", "infitar"],
    83: ["muthaffifin", "mutaffifin", "mutafifin"],
    84: ["insyiqaq", "inshiqaq", "insikak"],
    85: ["buruj", "buruuj"],
    86: ["thariq", "tariq", "thoriq"],
    87: ["ala", "alaa"],
    88: ["ghasyiyah", "ghasiyah", "ghashiyah"],
    89: ["fajr", "fajar"],
    90: ["balad"],
    91: ["syams", "shams"],
    92: ["lail", "layl"],
    93: ["dhuha", "duha"],
    94: ["insyirah", "syarh", "sharh", "alamnasyrah"],
    95: ["tin", "tiin"],
    96: ["alaq", "alak"],
    97: ["qadr", "qadar"],
    98: ["bayyinah", "bayina"],
    99: ["zalzalah", "zilzal"],
    100: ["adiyat", "aadiyat"],
    101: ["qariah", "qaariah"],
    102: ["takatsur", "takasur"],
    103: ["ashr", "asr"],
    104: ["humazah"],
    105: ["fil", "fiil"],
    106: ["quraisy", "quraish"],
    107: ["maun", "maauun"],
    108: ["kautsar", "kausar", "kawthar"],
    109: ["kafirun", "kaafirun", "kafiruun"],
    110: ["nashr", "nasr"],
    111: ["lahab", "masad"],
    112: ["ikhlas", "ikhlash"],
    113: ["falaq", "falak"],
    114: ["nas", "naas"],
}


def norm_surah_key(raw: str) -> str:
    s = str(raw).lower().strip()
    s = s.translate(str.maketrans({"\u2018": "", "\u2019": "", "'": "", "`": "", "-": " ", ".": " "}))
    # Buang awalan artikel Arab umum (al-, an-, ar-, as-, at-, az-, ad-, ash-, asy-, a-)
    s = re.sub(r"^(?:al|an|ar|as|at|az|ad|ash|asy|a)\s+", "", s)
    s = re.sub(r"[^a-z]", "", s)
    # Jika menempel tanpa spasi (mis. albaqarah, atthalaq, annisa)
    for pref in ("ash", "asy", "al", "an", "ar", "as", "at", "az", "ad"):
        if s.startswith(pref) and len(s) > len(pref) + 2:
            # Hati-hati dengan Ali Imran, Alam Nasyrah, Abasa, A'la
            if s not in {"aliimran", "aliimron", "alamnasyrah", "abasa", "anam", "araf", "ala", "alaq", "adiyat", "ashr", "anbiya", "anfal", "ankabut"}:
                s = s[len(pref):]
                break
    return s


def build_surah_lookup(quran_df: pd.DataFrame) -> dict[str, int]:
    lookup: dict[str, int] = {}
    for num, aliases in SURAH_ALIASES.items():
        for al in aliases:
            lookup[al] = num
            lookup[norm_surah_key(al)] = num
    for s_num, s_name in quran_df[["surah", "surah_name"]].drop_duplicates().itertuples(index=False):
        k = norm_surah_key(s_name)
        if k:
            lookup.setdefault(k, int(s_num))
        raw_k = re.sub(r"[^a-z]", "", str(s_name).lower())
        if raw_k:
            lookup.setdefault(raw_k, int(s_num))
    return lookup


def resolve_surah(name_raw: str, lookup: dict[str, int]) -> int | None:
    if name_raw.strip().isdigit():
        n = int(name_raw.strip())
        return n if 1 <= n <= 114 else None
    key = norm_surah_key(name_raw)
    if not key or len(key) < 3:
        return None
    if key in lookup:
        return lookup[key]
    matches = difflib.get_close_matches(key, list(lookup.keys()), n=1, cutoff=0.85)
    if matches:
        return lookup[matches[0]]
    return None


def extract_quran_qrels(islamqa_df: pd.DataFrame, quran_df: pd.DataFrame) -> pd.DataFrame:
    lookup = build_surah_lookup(quran_df)
    valid_verses = set(quran_df["doc_id"].astype(str))

    # Pola: (QS. Al-Baqarah: 185), (QS. 4:43), (Surat Ali Imron ayat 97), [Al-Maidah: 2-3]
    pat_qs = re.compile(
        r"(?:QS\.?|Q\.S\.?|Al-?Qur'?an\s+(?:Surah|Surat)|Surah|Surat)"
        r"\s+([A-Za-z0-9'\u2018\u2019\-\s]{1,30}?)"
        r"(?:\s*(?:[:.]|ayat)\s*)(\d{1,3})(?:\s*[-\u2013]\s*(\d{1,3}))?",
        re.IGNORECASE,
    )
    pat_bracket = re.compile(
        r"[\[(]\s*([A-Za-z][A-Za-z'\u2018\u2019\-\s]{2,26}?)\s*[:]\s*(\d{1,3})(?:\s*[-\u2013]\s*(\d{1,3}))?\s*[\])]",
        re.IGNORECASE,
    )

    pairs: set[tuple[str, str]] = set()
    for qid, ans in zip(islamqa_df["doc_id"], islamqa_df["jawaban"]):
        text = str(ans)
        for pat in (pat_qs, pat_bracket):
            for m in pat.finditer(text):
                s_raw, a_start_s, a_end_s = m.group(1), m.group(2), m.group(3)
                # Abaikan jika terlihat seperti nama kitab hadis
                low_s = s_raw.lower()
                if any(h in low_s for h in ("bukh", "muslim", "tirmid", "dawud", "daud", "nasa", "majah", "ahmad", "hr", "no", "hal", "juz", "bab")):
                    continue
                surah_num = resolve_surah(s_raw, lookup)
                if surah_num is None:
                    continue
                a_start = int(a_start_s)
                a_end = int(a_end_s) if a_end_s else a_start
                if a_end < a_start or (a_end - a_start) > 10:
                    a_end = a_start
                for ayah in range(a_start, a_end + 1):
                    did = f"{surah_num}:{ayah}"
                    if did in valid_verses:
                        pairs.add((str(qid), did))

    rows = sorted(pairs, key=lambda x: (int(x[0]) if x[0].isdigit() else 0, tuple(int(p) for p in x[1].split(":"))))
    df_out = pd.DataFrame(rows, columns=["query_id", "doc_id"])
    return df_out


BOOK_PATTERNS = {
    "bukhari": re.compile(r"(?:HR\.?\s*|Riwayat\s+|Shahih\s+|Sahih\s+)?(?:al-?)?bukh[ao]ri", re.IGNORECASE),
    "tirmidhi": re.compile(r"(?:HR\.?\s*|Riwayat\s+|Sunan\s+|Jami.?\s+)?(?:at-?)?tirmid?zi", re.IGNORECASE),
    "abudawud": re.compile(r"(?:HR\.?\s*|Riwayat\s+|Sunan\s+)?abu\s+daw?ud", re.IGNORECASE),
    "nasai": re.compile(r"(?:HR\.?\s*|Riwayat\s+|Sunan\s+)?(?:an-?)?nasa.?i", re.IGNORECASE),
    "ibnmajah": re.compile(r"(?:HR\.?\s*|Riwayat\s+|Sunan\s+)?ibnu?\s+majah", re.IGNORECASE),
}

NUM_AFTER_BOOK = re.compile(
    r"^\s*(?:[,;:]?\s*(?:dalam\s+[^,.:;\d]{2,35}[,:]?\s*)?(?:di\s+dalam\s+[^,.:;\d]{2,35}[,:]?\s*)?(?:hadis\s+|no\.?\s*|nomor\.?\s*|#|:)?\s*)(\d{1,5})(?!\s*[/\-]\s*\d)",
    re.IGNORECASE,
)


def extract_hadith_qrels(islamqa_df: pd.DataFrame, hadith_df: pd.DataFrame) -> pd.DataFrame:
    hadith_tokens_map: dict[str, tuple[set[str], str]] = {}
    for did, txt in zip(hadith_df["doc_id"], hadith_df["text_id"]):
        toks = set(preprocess(txt))
        hadith_tokens_map[str(did)] = (toks, str(txt))

    found: dict[tuple[str, str], int] = {}
    for qid, ans in zip(islamqa_df["doc_id"], islamqa_df["jawaban"]):
        text = str(ans)
        for book, pat in BOOK_PATTERNS.items():
            for m in pat.finditer(text):
                tail = text[m.end() : m.end() + 55]
                # Abaikan jilid Romawi seperti "II : 761"
                if re.match(r"^\s*[IVX]+\s*[:/]", tail):
                    continue
                nm = NUM_AFTER_BOOK.match(tail)
                if not nm:
                    continue
                num = int(nm.group(1))
                did = f"{book}:{num}"
                if did not in hadith_tokens_map:
                    continue
                # Hitung tumpang tindih kata ber-stem Indonesia dengan konteks jawaban sekitar sitasi
                win_start = max(0, m.start() - 400)
                win_end = min(len(text), m.end() + 120)
                win_toks = set(preprocess(text[win_start:win_end]))
                h_toks, _ = hadith_tokens_map[did]
                overlap = len(win_toks & h_toks)
                key = (str(qid), did)
                if key not in found or overlap > found[key]:
                    found[key] = overlap

    rows = []
    for (qid, did), ov in sorted(found.items(), key=lambda x: (int(x[0][0]) if x[0][0].isdigit() else 0, x[0][1])):
        rows.append({
            "query_id": qid,
            "doc_id": did,
            "overlap_tokens": int(ov),
            "terverifikasi": bool(ov >= 3),
        })
    return pd.DataFrame(rows, columns=["query_id", "doc_id", "overlap_tokens", "terverifikasi"])


def sample_anchors_for_inspection(
    islamqa_df: pd.DataFrame, q_qrels: pd.DataFrame, h_qrels: pd.DataFrame
) -> list[dict]:
    q_counts = q_qrels.groupby("query_id").size().to_dict()
    h_ver = h_qrels[h_qrels["terverifikasi"] == True]
    h_counts = h_ver.groupby("query_id").size().to_dict()

    df = islamqa_df.copy()
    df["n_q"] = df["doc_id"].map(lambda x: q_counts.get(x, 0))
    df["n_h"] = df["doc_id"].map(lambda x: h_counts.get(x, 0))
    df["rich_score"] = (df["n_q"] > 0).astype(int) * 2 + (df["n_h"] > 0).astype(int) * 2 + df["pertanyaan"].str.len().between(60, 450).astype(int)

    # Ambil 30 dokumen terstratifikasi di kategori utama
    cat_counts = df["kategori"].value_counts()
    alloc = {}
    for cat, cnt in cat_counts.items():
        if cat == "Lainnya":
            continue
        alloc[cat] = max(1, round(30 * cnt / len(df)))
    # Adjust total to exactly 30
    while sum(alloc.values()) > 30:
        top_c = max(alloc, key=lambda c: alloc[c])
        alloc[top_c] -= 1
    while sum(alloc.values()) < 30:
        top_c = max(alloc, key=lambda c: cat_counts[c])
        alloc[top_c] += 1

    anchors = []
    for cat, k_take in alloc.items():
        pool = df[df["kategori"] == cat].sort_values(
            ["rich_score", "n_q", "n_h", "doc_id"], ascending=[False, False, False, True]
        )
        # Filter judul yang jelas panjangnya 25..120 char
        pool = pool[pool["judul"].str.len().between(22, 130)]
        picked = pool.head(k_take)
        for _, r in picked.iterrows():
            anchors.append({
                "doc_id": r["doc_id"],
                "kategori": r["kategori"],
                "judul": r["judul"],
                "pertanyaan": r["pertanyaan"][:220],
                "n_q": int(r["n_q"]),
                "n_h": int(r["n_h"]),
            })
    return anchors


# 30 Pasangan Soal Uji (diisi setelah inspeksi kandidat aktual)
CURATED_TEST_PAIRS: list[tuple[str, str, str]] = [
    ("256895", "Hikmah Dari Kewajiban Haji & Umroh dan Urutannya", "Apa manfaat dan alasan filosofis di balik perintah beribadah ke Tanah Suci beserta tata tertib pelaksanaannya?"),
    ("6744", "Ziarah Kubur dan Menghadiri Acara yang Diklaim Dihadiri oleh Ruh Para Wali", "Bolehkah berkunjung ke makam dan mengikuti perayaan haul tahunan yang dianggap mendatangkan arwah orang saleh?"),
    ("34808", "10 Nasehat Bagi Orang Yang Kehilangan Harta Mereka Pada Perusahaan Investasi", "Apa saran dan tuntunan Islam bagi nasabah yang bangkrut atau rugi karena menanamkan modalnya pada suatu bisnis?"),
    ("72216", "TIDAK INGAT BILANGAN SHALAT DAN HARI PUASA YANG MENJADI TANGGUNG JAWABNYA. APA YANG HARUS DILAKUKAN?", "Bagaimana cara mengganti utang ibadah wajib yang terlewat di masa lalu apabila lupa jumlah pastinya?"),
    ("106527", "Bagaimanakah shalat dan puasanya mereka yang tinggal Di daerah yang siangnya lebih panjang atau mataharinya tidak terbenam?", "Bagaimana aturan beribadah bagi muslim yang menetap di wilayah kutub dengan durasi siang hampir seharian penuh?"),
    ("5842", "Tata cara shalat dan puasa di daerah yang siangnya terus menerus Atau malamnya terus menerus", "Bagaimana penentuan jadwal sahur, berbuka, dan waktu ibadah di negeri yang mengalami matahari bersinar sepanjang musim panas?"),
    ("50693", "Tidak Mungkin Seorangpun Menentukan Suatu Malam Itu Adalah Lailatul Qadar", "Bolehkah beribadah malam secara khusus hanya pada satu tanggal tertentu karena yakin itulah malam kemuliaan?"),
    ("245549", "Kalau Tidak Diizinkan Shalat Di Rumah Sakit, Apakah Dibolehkan Mengakhirkannya?", "Bolehkah menunda waktu ibadah ketika menjaga pasien di ruang ICU klinik medis yang melarang aktivitas tersebut?"),
    ("67280", "Mana Yang Lebih Utama Pada Bulan Ramadhan Zakat Mal atau Memberi Makan Orang-orang Fakir ?", "Ketika bulan suci tiba, manakah sedekah yang lebih afdal antara menunaikan kewajiban harta atau berbagi santapan untuk kaum duafa?"),
    ("37820", "TIDAK DITERIMA PUASA ORANG YANG MENINGGALKAN SHALAT", "Apakah sah amalan menahan lapar dan dahaga di bulan suci jika pelakunya masih melalaikan kewajiban lima waktu?"),
    ("209517", "Bagaimana Caranya Bersuci dan Melaksanakan Shalat, Sementara Gips Masih Terpasang di Tangan Kanannya ?", "Bagaimana tuntunan berwudhu dan beribadah bagi seseorang yang mengalami patah tulang lengan dan dibalut perban keras?"),
    ("336476", "Hukumnya Serangga Yang Hinggap di Makanan", "Bolehkah menyantap hidangan atau minuman apabila ada semut maupun lalat yang mati terjatuh ke dalamnya?"),
    ("343360", "Apakah Kandungan Air Berubah Ketika Dibacakan Al-Al-Qur'an Atasnya?", "Benarkah klaim ilmiah bahwa struktur molekul cairan bisa berubah atau memiliki memori setelah diruqyah dengan ayat suci?"),
    ("93723", "Bagaimana Menjaga Puasa di Tengah Banyaknya Kemaksiatan Dimana-mana?", "Tips memelihara kesempurnaan dan pahala saum saat berada di lingkungan yang penuh dosa serta godaan?"),
    ("36863", "Petunjuk Islam Bagi Para Peziarah Ke Masjid Nabawi", "Apa saja adab dan amalan yang disyariatkan bagi jamaah yang hendak berkunjung ke rumah ibadah Rasulullah di Madinah?"),
    ("119955", "Hukum Orang Yang Mengatakan: Sesungguhnya Kemiskinan Kaum Muslimin Akibat Banyak Keturunan", "Bagaimana pandangan syariat mengenai anggapan bahwa kesusahan ekonomi umat disebabkan tingginya jumlah kelahiran anak?"),
    ("10680", "Apakah Hak-Hak Suami Isteri?", "Apa saja kewajiban timbal balik antara pasangan pria dan wanita dalam ikatan rumah tangga menurut ajaran agama?"),
    ("133144", "Undang-undang Yang Melarang Poligami atau Menyulitkannya", "Bagaimana hukum peraturan negara yang mengharamkan pernikahan lebih dari satu istri atau memberi hak gugatan cerai karenanya?"),
    ("31805", "Timbangan Amal dan Pembagian Lembaran Amal Pada Hari Kiamat", "Bagaimana proses penyerahan buku catatan perbuatan serta penimbangan kebajikan dan keburukan manusia kelak di akhirat?"),
    ("286826", "Penciptaan Neraka, dan Keberadaannya Sekarang", "Apakah tempat siksaan abadi bagi pendosa saat ini sudah benar-benar diciptakan oleh Tuhan atau baru akan ada nanti?"),
    ("217522", "Semua Yang Bertauhid Akan Masuk Surga, Kenapa Umat Islam Masih Beramal ?", "Mengapa kaum mukmin tetap diperintahkan melakukan kebajikan apabila jaminan surga sudah diberikan kepada pemilik iman murni?"),
    ("228612", "Bagaimana Cara Menumbuhkan Ketakwaan Kepada Allah dalam Hati", "Amalan apa yang dapat mempertebal keimanan serta menjauhkan diri dari kelalaian hiburan duniawi dan tontonan sia-sia?"),
    ("289765", "Apakah Syarat-syarat Taubat Nasuha. Dan Apakah Makna Sabda Nabi Shallallahu 'Alaihi wa Sallam, \"Penyesalan adalah taubat.\"", "Apa saja rukun agar permohonan ampun kepada Sang Pencipta diterima dan sahkah tanpa rasa sesal di hati atas kesalahan silam?"),
    ("111596", "Bertanya Tentang Jalan Masuknya Iblis Mengganggu Nabi Adam", "Bagaimana cara setan membisikkan godaan dan menipu manusia pertama padahal ia telah diusir keluar dari taman surga?"),
    ("238889", "Seorang Nashrani Menemukan Penyebutan Nabi Kita Shallallahu alaihi wa Sallam Dalam Kitab Mereka", "Bagaimana tanggapan terhadap penganut agama Kristen yang menemukan nubuat tentang kedatangan utusan terakhir di dalam Injil?"),
    ("287792", "Bagaimana Generasi Salaf Bisa Sampai Pada Kekuatan Iman ?", "Apa rahasia keteguhan spiritual dan keajaiban karamah yang dialami kaum terdahulu yang saleh dalam sejarah umat?"),
    ("300053", "Bagaimana Akhlak Baik Menjadi Yang Paling Berat Dalam Timbangan, Padahal Tauhid Yang Paling Berat ?", "Bagaimana memadukan hadis tentang keutamaan budi pekerti luhur dengan kedudukan kalimat syahadat sebagai amalan terberat?"),
    ("143946", "Bagaimana Seseorang Menjaga Dirinya Dari Fitnah Agama ?", "Upaya apa yang wajib ditempuh seorang hamba agar selamat dari ujian kesesatan keyakinan dan penyimpangan akidah?"),
    ("103040", "Apakah Pemimpin Atau Presiden Yang Tidak Berhukum Dengan Syari'at Islam Boleh Dan Layak Dipilih??", "Apakah sah mengangkat kepala pemerintahan atau calon penguasa yang tidak menerapkan hukum Tuhan dalam kepemimpinannya?"),
    ("302114", "Pertanyaan Seputar Kedudukan Wanita, Akalnya yang Kurang dan Tercipta dari Tulang Rusuk", "Bagaimana penjelasan hadis mengenai martabat kaum perempuan yang sering disalahpahami soal kekurangan nalar dan asal penciptaan?"),
]


def build_question_qrels(islamqa_df: pd.DataFrame) -> pd.DataFrame:
    if not CURATED_TEST_PAIRS:
        raise RuntimeError("CURATED_TEST_PAIRS masih kosong. Jalankan --inspect-anchors dulu lalu isi CURATED_TEST_PAIRS.")
    iq_map = islamqa_df.set_index("doc_id")
    rows = []
    for i, (did, asli_q, para_q) in enumerate(CURATED_TEST_PAIRS, start=1):
        assert did in iq_map.index, f"doc_id {did} tidak ditemukan di data/islamqa.csv"
        kat = str(iq_map.loc[did, "kategori"])
        rows.append({"query_id": f"Q{i:02d}", "jenis": "asli", "doc_id": did, "kategori": kat, "query": asli_q})
        rows.append({"query_id": f"P{i:02d}", "jenis": "parafrase", "doc_id": did, "kategori": kat, "query": para_q})
    return pd.DataFrame(rows, columns=["query_id", "jenis", "doc_id", "kategori", "query"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inspect-anchors", action="store_true", help="Ekstrak Quran/Hadith qrels dan cetak 30 kandidat anchor IslamQA")
    args = parser.parse_args()

    islamqa_df = pd.read_csv(DATA_DIR / "islamqa.csv", dtype={"doc_id": str})
    quran_df = pd.read_csv(DATA_DIR / "quran.csv", dtype={"doc_id": str})
    hadith_df = pd.read_csv(DATA_DIR / "hadith.csv", dtype={"doc_id": str})

    q_qrels = extract_quran_qrels(islamqa_df, quran_df)
    q_qrels.to_csv(DATA_DIR / "qrels_quran.csv", index=False, encoding="utf-8")
    print(f"[Qrels Quran] {len(q_qrels)} pasangan dari {q_qrels['query_id'].nunique()} artikel IslamQA")

    h_qrels = extract_hadith_qrels(islamqa_df, hadith_df)
    h_qrels.to_csv(DATA_DIR / "qrels_hadith.csv", index=False, encoding="utf-8")
    n_ver = int(h_qrels["terverifikasi"].sum())
    n_ver_q = int(h_qrels.loc[h_qrels["terverifikasi"], "query_id"].nunique())
    print(f"[Qrels Hadith] {len(h_qrels)} total pasangan | {n_ver} terverifikasi ({n_ver_q} artikel unik)")

    if args.inspect_anchors:
        anchors = sample_anchors_for_inspection(islamqa_df, q_qrels, h_qrels)
        (OUTPUTS_DIR / "_candidate_anchors.json").write_text(
            json.dumps(anchors, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\n=== {len(anchors)} Kandidat Anchor IslamQA ID ===")
        for i, a in enumerate(anchors, 1):
            print(f"{i:2d}. [{a['doc_id']}] ({a['kategori']}) [Q:{a['n_q']} H:{a['n_h']}]")
            print(f"    Judul: {a['judul']}")
            print(f"    Tanya: {a['pertanyaan'][:160]}")
        return

    qq_df = build_question_qrels(islamqa_df)
    qq_df.to_csv(DATA_DIR / "qrels_question.csv", index=False, encoding="utf-8")
    print(f"[Qrels Question] {len(qq_df)} soal uji ({(qq_df['jenis']=='asli').sum()} asli + {(qq_df['jenis']=='parafrase').sum()} parafrase)")

    # Log qrels summary into data_collection_stats.json
    stats_path = OUTPUTS_DIR / "data_collection_stats.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        stats["qrels"] = {
            "question_total": int(len(qq_df)),
            "question_asli": int((qq_df["jenis"] == "asli").sum()),
            "question_parafrase": int((qq_df["jenis"] == "parafrase").sum()),
            "quran_pairs": int(len(q_qrels)),
            "quran_unique_queries": int(q_qrels["query_id"].nunique()),
            "hadith_pairs_total": int(len(h_qrels)),
            "hadith_pairs_verified": int(n_ver),
            "hadith_verified_unique_queries": int(n_ver_q),
        }
        stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
