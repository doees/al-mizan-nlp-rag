"""LLM lewat Ollama: prompt, pembuatan jawaban, dan pengecekan sitasi."""
import re

import ollama

from .config import LLM_OPTIONS

SYSTEM_PROMPT = (
    "Anda adalah asisten pengetahuan Islam AL-MIZAN yang menjawab pertanyaan HANYA berdasarkan sumber rujukan yang diberikan. "
    "Jangan menggunakan pengetahuan di luar sumber dan jangan mengeluarkan fatwa pribadi. "
    "Beberapa sumber mungkin kurang relevan: abaikan sumber yang tidak relevan dan jangan memaksakan keterkaitan. "
    "Wajib cantumkan ID sumber persis di dalam kurung siku, satu ID per kurung siku, "
    "contoh: [QA-12345], [QS 2:275], [bukhari:6018]. Hanya kutip ID yang tercantum di sumber. "
    "Gunakan Bahasa Indonesia yang jelas, santun, dan akurat. "
    "Jika sumber tidak menjawab pertanyaan secara langsung, nyatakan hal tersebut secara jujur. "
    "Akhiri dengan pengingat singkat untuk berkonsultasi dengan ustadz atau ulama yang kompeten."
)

USER_TEMPLATE = """Pertanyaan: {question}

Sumber Rujukan:
{sources}

Susun jawaban ringkas yang akurat dalam Bahasa Indonesia (3–6 kalimat) hanya berdasarkan sumber di atas, lengkap dengan sitasi ID sumber dalam kurung siku."""


def build_prompt(question, sources):
    """sources: list of (source_id, text), contoh ("QS 2:275", "Those who consume interest ...")."""
    blocks = [f"[{sid}] {text}" for sid, text in sources]
    return USER_TEMPLATE.format(question=question, sources="\n\n".join(blocks))


def list_llms():
    """Model chat yang terpasang di Ollama (model embedding tidak ikut)."""
    names = [m.model for m in ollama.list().models]
    return sorted(n for n in names if "embed" not in n)


def generate(prompt, model, stream=False):
    """stream=False -> string jawaban; stream=True -> generator potongan teks (untuk Streamlit)."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}]
    if not stream:
        response = ollama.chat(model=model, messages=messages, options=LLM_OPTIONS)
        return response["message"]["content"].strip()
    chunks = ollama.chat(model=model, messages=messages, options=LLM_OPTIONS, stream=True)
    return (chunk["message"]["content"] for chunk in chunks)


# ---------------------------------------------------------------- sitasi
_BRACKET = re.compile(r"[\[(]([^\])]{2,80})[\])]")
_ID = re.compile(r"QA\s*-\s*\d+|QS\.?\s*\d+\s*:\s*\d+|[A-Za-z][A-Za-z' ]{1,20}:\s*\d+", re.I)


def normalize_id(source_id):
    """'ibn Majah: 3672' -> 'ibnmajah:3672', 'QS 2:275' -> 'qs2:275'."""
    s = re.sub(r"[\s.']", "", str(source_id)).lower()
    # Normalisasi variasi penulisan nama kitab dari LLM (mis. ibnumajah -> ibnmajah, tirmidzi -> tirmidhi)
    s = s.replace("ibnumajah", "ibnmajah").replace("abudaud", "abudawud").replace("tirmidzi", "tirmidhi")
    return s


def check_citations(answer, source_ids):
    """Mencari sitasi di jawaban (format [..] maupun (..), boleh beberapa ID dalam satu kurung).

    Mengembalikan (sitasi_valid, sitasi_tidak_valid). Tidak valid = ID yang tidak ada di sumber.
    """
    given = {normalize_id(s) for s in source_ids}
    cited = {normalize_id(m) for inside in _BRACKET.findall(answer) for m in _ID.findall(inside)}
    return sorted(cited & given), sorted(cited - given)


# ---------------------------------------------------------------- web (dwibahasa & ramah awam)
_ID_WORDS = {
    # Kata tanya, hubung, dan fungsi Bahasa Indonesia
    "apa", "apakah", "bagaimana", "bagaimanakah", "mengapa", "kenapa", "kapan", "dimana",
    "siapa", "berapa", "mana", "bolehkah", "haruskah", "wajibkah", "bisakah", "benarkah",
    "adakah", "sudahkah", "mungkinkah", "perlukah", "halalkah", "haramkah", "sahkah",
    "boleh", "tidak", "bukan", "jangan", "belum", "sudah", "telah", "sedang", "akan",
    "bisa", "dapat", "harus", "wajib", "makruh", "mubah", "yang", "dan", "atau",
    "tetapi", "tapi", "namun", "karena", "sebab", "jika", "kalau", "bila", "apabila",
    "ketika", "saat", "waktu", "sebelum", "sesudah", "setelah", "selama", "tanpa",
    "tentang", "mengenai", "terhadap", "untuk", "bagi", "kepada", "dari", "pada",
    "dengan", "oleh", "sebagai", "seperti", "agar", "supaya", "hingga", "sampai",
    "kecuali", "serta", "maupun", "dalam", "ke", "atas", "bawah", "antara",
    "sesuai", "menurut", "berdasarkan", "saya", "aku", "kamu", "anda", "kita", "kami",
    "mereka", "dia", "ia", "beliau", "orang", "seseorang", "manusia", "umat",
    "ini", "itu", "tersebut", "lain", "semua", "setiap", "banyak", "sedikit",
    "lebih", "paling", "sangat", "sekali", "hanya", "saja", "juga", "pun", "lagi", "masih",
    # Kosakata keislaman & keseharian Indonesia
    "hukum", "hukumnya", "dalil", "dalilnya", "arti", "artinya", "makna", "maknanya",
    "pengertian", "penjelasan", "syarat", "rukun", "tata", "cara", "caranya",
    "pandangan", "pendapat", "mazhab", "doa", "doanya", "bacaan", "niat",
    "sholat", "shalat", "salat", "subuh", "zuhur", "dzuhur", "ashar", "maghrib", "isya",
    "jumat", "tahajud", "dhuha", "witir", "tarawih", "tayammum", "mandi", "junub", "haid", "nifas",
    "puasa", "ramadhan", "buka", "sahur", "fidyah", "qadha", "infaq", "infak", "sedekah",
    "umroh", "kurban", "qurban", "aqiqah", "bunga", "pinjaman", "hutang", "utang",
    "kredit", "cicilan", "gadai", "jual", "beli", "dagang", "usaha", "kerja", "gaji",
    "harta", "waris", "warisan", "ghibah", "fitnah", "hasad", "iri", "dengki", "sombong",
    "riya", "syirik", "bidah", "kufur", "murtad", "taubat", "tobat", "pahala", "dosa",
    "azab", "siksa", "ampunan", "ikhlas", "sabar", "syukur", "tawakal",
    "orangtua", "tua", "ayah", "ibu", "anak", "suami", "istri", "keluarga", "menikah",
    "kawin", "talak", "cerai", "aurat", "jilbab", "kerudung", "pacaran",
    "hujan", "angin", "gempa", "musibah", "sakit", "mati", "meninggal", "wafat", "jenazah",
    "kubur", "kuburan", "kiamat", "surga", "neraka", "malaikat", "setan", "syaitan",
    "nabi", "rasul", "sahabat", "berbakti", "durhaka", "menghormati", "membantu", "menolong",
    "berdoa", "meminta", "makan", "minum", "najis", "suci", "bersih", "fakta", "bohong",
    "jujur", "adil", "zalim", "dzalim", "hadis", "hadits", "riwayat", "shahih", "dhaif",
    "keutamaan", "manfaat", "bahaya", "larangan", "perintah", "anjuran", "hukuman",
}

_EN_WORDS = {
    "the", "is", "are", "was", "were", "am", "be", "been", "being",
    "what", "how", "why", "when", "where", "who", "whom", "whose", "which",
    "does", "do", "did", "can", "could", "should", "would", "will", "shall", "may", "might", "must",
    "in", "on", "at", "to", "for", "of", "from", "with", "by", "about", "into", "onto", "upon",
    "between", "among", "during", "without", "against", "through", "under", "over",
    "and", "or", "but", "if", "then", "because", "while", "although", "though", "unless", "until", "whether",
    "i", "you", "he", "she", "it", "we", "they", "my", "your", "his", "her", "its", "our", "their",
    "me", "him", "us", "them", "this", "that", "these", "those", "there", "here",
    "not", "nor", "only", "just", "even", "also", "very", "much", "many", "more", "most",
    "some", "any", "every", "each", "all", "both", "other", "another",
    "mean", "means", "meaning", "ruling", "rulings", "permissible", "allowed", "forbidden",
    "prohibited", "obligatory", "recommended", "reward", "rewards", "punishment", "sin", "sins",
    "prayer", "prayers", "fasting", "charity", "marriage", "divorce", "parents", "family",
    "prophet", "messenger", "groups", "mixed", "envy", "patience", "hardship", "someone",
    "true", "make", "take", "give", "say", "said", "use", "used", "using", "wear", "wearing",
    "count", "counting", "leave", "left", "come", "back", "forgive", "forgiven", "repent",
    "repentance", "blessing", "blessings", "heart", "deeds", "good", "bad", "wrong", "right",
    "person", "people", "islamic", "interest", "rain", "verse", "verses",
}

_ARABIC_KAH_EXCEPTIONS = {"makkah", "nikah", "sadaqah", "zakah", "barakah", "halakah", "mamlakah", "rakah"}
_ID_NYA_EXCEPTIONS = {"kenya", "lasagna"}

WEB_SYSTEM_PROMPTS = {
    "id": (
        "Anda adalah asisten pengetahuan Islam AL-MIZAN yang membantu orang awam memahami rujukan Islam. "
        "Jawablah pertanyaan HANYA berdasarkan sumber yang diberikan di bawah ini. "
        "Jangan menggunakan pengetahuan di luar sumber dan jangan mengeluarkan fatwa mandiri. "
        "Abaikan sumber yang tidak relevan dan jangan memaksakan keterkaitan. "
        "Gunakan Bahasa Indonesia yang jelas, santun, dan mudah dipahami orang awam. "
        "WAJIB cantumkan ID sumber persis seperti yang tertulis dalam kurung siku, satu ID per kurung siku, "
        "contoh: [QA-12345], [QS 2:275], [bukhari:2085]. Jangan mengubah atau menerjemahkan ID sumber. "
        "Jika sumber yang tersedia belum menjawab pertanyaan secara langsung, sampaikan hal tersebut dengan jujur. "
        "Akhiri dengan pengingat singkat dan sopan agar pengguna tetap berkonsultasi kepada ulama atau ustadz yang kompeten."
    ),
    "en": (
        "You are AL-MIZAN, an Islamic knowledge assistant helping everyday readers understand authentic references. "
        "Answer the question using ONLY the sources provided below. "
        "Do not use outside knowledge and do not issue your own fatwa. "
        "Ignore irrelevant sources and never force a connection. "
        "Write in clear, polite, easy-to-understand English. "
        "You MUST cite every statement with the exact source ID in square brackets, one ID per bracket, "
        "e.g. [QA-12345], [QS 2:275], [bukhari:2085]. Never modify or translate the source IDs. "
        "If the provided sources do not directly answer the question, state that clearly. "
        "End with a brief, polite reminder to consult a qualified scholar."
    ),
}

WEB_USER_TEMPLATES = {
    "id": (
        "Pertanyaan Pengguna: {question}\n\n"
        "Sumber Rujukan Terverifikasi:\n{sources}\n\n"
        "Susun ringkasan jawaban yang jelas dan ramah pembaca awam dalam Bahasa Indonesia (3–6 kalimat) "
        "hanya berdasarkan sumber relevan di atas, lengkap dengan sitasi ID sumber dalam kurung siku."
    ),
    "en": (
        "User Question: {question}\n\n"
        "Verified Sources:\n{sources}\n\n"
        "Write a clear, accessible answer in English (3–6 sentences) based only on the relevant sources above, "
        "complete with exact source ID citations in square brackets."
    ),
}

TRANSLATE_SYSTEM_PROMPT = (
    "You are a precise translator for an Islamic knowledge search engine (IslamQA, Quran, and Hadith). "
    "Translate the user's Indonesian query into one short, clear English search query. "
    "Output ONLY 1 line of English text with NO quotation marks, NO numbering, and NO explanation."
)

WEB_LLM_OPTIONS = {"temperature": 0.1, "num_ctx": 4096, "num_predict": 550}
TRANSLATE_LLM_OPTIONS = {"temperature": 0.0, "num_ctx": 1024, "num_predict": 45}


def strip_thinking(text: str) -> str:
    """Menghapus blok <think>...</think> bila model mengeluarkannya."""
    return re.sub(r"<think>.*?</think>", "", str(text), flags=re.S | re.I).strip()


def detect_language(query: str) -> str:
    """Mendeteksi bahasa query: mengembalikan 'id' untuk Bahasa Indonesia, selain itu 'en'."""
    text = str(query or "").strip().lower()
    if not text:
        return "en"

    tokens = re.findall(r"[a-z]+(?:'[a-z]+)?", text)
    if not tokens:
        return "en"

    id_score = 0
    en_score = 0

    for tok in tokens:
        if tok in _ID_WORDS:
            id_score += 2
        elif tok.endswith("nya") and len(tok) > 4 and tok not in _ID_NYA_EXCEPTIONS:
            id_score += 2
        elif tok.endswith("kah") and len(tok) > 5 and tok not in _ARABIC_KAH_EXCEPTIONS:
            id_score += 2

        if tok in _EN_WORDS:
            en_score += 2
        elif tok.endswith(("'s", "n't", "'re", "'ve", "'ll", "'m")):
            en_score += 2

    if id_score > en_score:
        return "id"
    return "en"


def translate_query_for_search(query: str, model: str) -> str:
    """Menerjemahkan query Bahasa Indonesia ke kalimat pencarian Bahasa Inggris singkat & jelas."""
    raw_query = str(query or "").strip()
    if not raw_query:
        return raw_query
    try:
        resp = ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": TRANSLATE_SYSTEM_PROMPT},
                {"role": "user", "content": raw_query},
            ],
            options=TRANSLATE_LLM_OPTIONS,
        )
        cleaned = strip_thinking(resp["message"]["content"])
        lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        if not lines:
            return raw_query
        candidate = lines[0]
        candidate = re.sub(r"^(translation|english|query)\s*:\s*", "", candidate, flags=re.I).strip()
        candidate = candidate.strip(" \"'“”‘’`").strip()
        return candidate if candidate else raw_query
    except Exception:
        return raw_query


def _stream_without_thinking(chunks):
    """Generator streaming yang memfilter blok <think>...</think> bila muncul di awal/tengah."""
    buf = ""
    in_think = False
    for chunk in chunks:
        piece = chunk.get("message", {}).get("content", "") if isinstance(chunk, dict) else chunk["message"]["content"]
        if not piece:
            continue
        buf += piece
        while buf:
            if in_think:
                end_idx = buf.lower().find("</think>")
                if end_idx == -1:
                    # Sisakan ekor pendek jika </think> terpotong di batas chunk
                    if len(buf) > 16:
                        buf = buf[-16:]
                    break
                buf = buf[end_idx + 8:].lstrip()
                in_think = False
                continue

            start_idx = buf.lower().find("<think>")
            if start_idx != -1:
                if start_idx > 0:
                    yield buf[:start_idx]
                buf = buf[start_idx + 7:]
                in_think = True
                continue

            # Cegah tag <think> terpotong di ujung chunk (misal "<thi")
            lt_idx = buf.rfind("<")
            if lt_idx != -1 and "<think>".startswith(buf[lt_idx:].lower()):
                if lt_idx > 0:
                    yield buf[:lt_idx]
                    buf = buf[lt_idx:]
                break

            yield buf
            buf = ""

    if buf and not in_think:
        yield buf


def generate_web_answer(
    query: str,
    sources: list[tuple[str, str]],
    model: str,
    lang: str = "id",
    stream: bool = True,
):
    """Menghasilkan ringkasan jawaban RAG dwibahasa ('id' / 'en') yang ramah awam."""
    norm_lang = "id" if lang == "id" else "en"
    blocks = [f"[{sid}] {text}" for sid, text in sources]
    sources_text = "\n\n".join(blocks) if blocks else (
        "(Tidak ada sumber rujukan yang ditemukan.)" if norm_lang == "id" else "(No relevant sources found.)"
    )
    user_prompt = WEB_USER_TEMPLATES[norm_lang].format(question=query, sources=sources_text)
    messages = [
        {"role": "system", "content": WEB_SYSTEM_PROMPTS[norm_lang]},
        {"role": "user", "content": user_prompt},
    ]

    if not stream:
        response = ollama.chat(model=model, messages=messages, options=WEB_LLM_OPTIONS)
        return strip_thinking(response["message"]["content"])

    chunks = ollama.chat(model=model, messages=messages, options=WEB_LLM_OPTIONS, stream=True)
    return _stream_without_thinking(chunks)


def translate_qa_to_indonesian(title: str, question: str, answer: str, model: str) -> dict[str, str]:
    """Menerjemahkan satu tanya-jawab IslamQA ke Bahasa Indonesia secara on-demand."""
    trimmed_q = " ".join(str(question).split()[:260])
    trimmed_a = " ".join(str(answer).split()[:650])
    sys_msg = (
        "You are a precise translator from English to natural, polite Indonesian for Islamic Q&A articles. "
        "You MUST translate ALL THREE parts (Title, Question, and Answer) into Indonesian — never leave the Title in English. "
        "Keep standard Islamic terms accurate (e.g., riba, shalat, zakat, ghibah, QS, HR). "
        "Preserve the exact section markers ===JUDUL===, ===PERTANYAAN===, and ===JAWABAN===."
    )
    user_msg = (
        "Terjemahkan KETIGA bagian berikut (Judul, Pertanyaan, dan Jawaban) ke Bahasa Indonesia yang jelas dan alami. "
        "Pastikan ===JUDUL=== juga diterjemahkan ke Bahasa Indonesia (bukan bahasa Inggris), lalu tulis tepat dengan 3 penanda berikut:\n\n"
        "===JUDUL===\n(terjemahan judul dalam Bahasa Indonesia)\n"
        "===PERTANYAAN===\n(terjemahan pertanyaan dalam Bahasa Indonesia)\n"
        "===JAWABAN===\n(terjemahan jawaban dalam Bahasa Indonesia)\n\n"
        f"TITLE:\n{title}\n\nQUESTION:\n{trimmed_q}\n\nANSWER:\n{trimmed_a}"
    )
    resp = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
        options={"temperature": 0.1, "num_ctx": 4096, "num_predict": 1100},
    )
    raw = strip_thinking(resp["message"]["content"])
    m = re.search(
        r"===JUDUL===\s*(.*?)\s*===PERTANYAAN===\s*(.*?)\s*===JAWABAN===\s*(.*)",
        raw,
        flags=re.S | re.I,
    )
    if m:
        return {
            "judul_id": m.group(1).strip(),
            "pertanyaan_id": m.group(2).strip(),
            "jawaban_id": m.group(3).strip(),
        }
    return {
        "judul_id": str(title).strip(),
        "pertanyaan_id": str(question).strip(),
        "jawaban_id": raw or str(answer).strip(),
    }
