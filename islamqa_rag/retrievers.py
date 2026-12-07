"""12 Metode Retrieval Bahasa Indonesia dengan antarmuka seragam:
search(query, k) -> [(doc_id, skor), ...]

Kategori 1 — Leksikal / Sparse (Preprocessing ID + Sastrawi):
  1. TfidfRetriever      : TF-IDF sublinear + Cosine Similarity
  2. BM25OkapiRetriever  : BM25 Okapi
  3. BM25PlusRetriever   : BM25+ (lower-bound delta untuk dokumen panjang)

Kategori 2 — Distributional & Neural Sparse:
  4. Word2VecRetriever   : Word2Vec (gensim) berbobot TF-IDF
  5. Doc2VecRetriever    : Doc2Vec PV-DBOW (gensim)
  6. SpladeRetriever     : Multilingual SPLADE (neural sparse expansion)

Kategori 3 — Dense Bi-Encoder Multilingual:
  7. DenseE5Retriever    : intfloat/multilingual-e5-small (384-dim)
  8. DenseNomicRetriever : nomic-embed-text-v2-moe via Ollama (768-dim)
  9. DenseBgeM3Retriever : BAAI/bge-m3 (1024-dim)

Kategori 4 — Hybrid Fusion & Reranking:
 10. HybridRRFRetriever       : Reciprocal Rank Fusion setara (BM25 + Dense Terbaik)
 11. WeightedHybridRetriever  : Fusion 3-jalur berbobot (BM25+ + SPLADE + Dense)
 12. RerankRetriever          : Dua tahap Cross-Encoder mmarco-mMiniLMv2-L12-H384-v1
"""

from __future__ import annotations

import json
import os
import re
from collections import OrderedDict
from pathlib import Path
from typing import Callable

import numpy as np
import ollama
import scipy.sparse as sp
from rank_bm25 import BM25Okapi, BM25Plus
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import (
    BGEM3_MODEL,
    E5_MODEL,
    E5_QUERY_PREFIX,
    EMB_DIR,
    HF_CACHE,
    HYBRID_DEPTH,
    NOMIC_MODEL,
    NOMIC_QUERY_PREFIX,
    RERANK_DEPTH,
    RERANK_MODEL,
    RRF_K,
    SPLADE_MODEL,
    SPLADE_TOP_K_TOKENS,
)

# ---------------------------------------------------------------- Indonesian Preprocessing
ID_STOPWORDS: frozenset[str] = frozenset({
    "ada", "adalah", "adanya", "adapun", "agak", "agaknya", "agar", "akan", "akankah",
    "akhir", "akhiri", "akhirnya", "aku", "akulah", "amat", "amatlah", "anda", "andalah",
    "antar", "antara", "antaranya", "apa", "apaan", "apabila", "apakah", "apalagi",
    "apatah", "artinya", "asal", "asalkan", "atas", "atau", "ataukah", "ataupun",
    "awal", "awalnya", "bagai", "bagaikan", "bagaimana", "bagaimanakah", "bagaimanapun",
    "bagi", "bagian", "bahkan", "bahwa", "bahwasanya", "baik", "bakal", "bakalan",
    "balik", "banyak", "bapak", "baru", "bawah", "beberapa", "begini", "beginian",
    "beginikah", "beginilah", "begitu", "begitukah", "begitulah", "begitupun", "bekerja",
    "belakang", "belakangan", "beliau", "belum", "belumlah", "benar", "benarkah",
    "benarlah", "berada", "berakhir", "berakhirlah", "berakhirnya", "berapa", "berapakah",
    "berapalah", "berapapun", "berarti", "berawal", "berbagai", "berdatangan", "beri",
    "berikan", "berikut", "berikutnya", "berjumlah", "berkali", "berkata", "berkehendak",
    "berkeinginan", "berkenaan", "berlainan", "berlalu", "berlangsung", "berlebihan",
    "bermacam", "bermaksud", "bermula", "bersama", "bersiap", "bertanya", "berturut",
    "bertutur", "berujar", "berupa", "besar", "betul", "betulkah", "biasa", "biasanya",
    "bila", "bilakah", "bisa", "bisakah", "boleh", "bolehkah", "bolehlah", "buat",
    "bukan", "bukankah", "bukanlah", "bukannya", "bulan", "bung", "cara", "caranya",
    "cukup", "cukupkah", "cukuplah", "cuma", "dahulu", "dalam", "dan", "dapat", "dari",
    "daripada", "datang", "dekat", "demi", "demikian", "demikianlah", "dengan",
    "depan", "di", "dia", "diakhiri", "diakhirinya", "dialah", "diantara", "diantaranya",
    "diberi", "diberikan", "diberikannya", "dibuat", "dibuatnya", "didapat", "didatangkan",
    "digunakan", "diibaratkan", "diibaratkannya", "diingat", "diingatkan", "diinginkan",
    "dijawab", "dijelaskan", "dijelaskannya", "dikarenakan", "dikatakan", "dikatakannya",
    "dikerjakan", "diketahui", "diketahuinya", "dikira", "dilakukan", "dilalui",
    "dilihat", "dimaksud", "dimaksudkan", "dimaksudkannya", "dimaksudnya", "diminta",
    "dimintai", "dimisalkan", "dimulai", "dimulailah", "dimulainya", "dimungkinkan",
    "dini", "dipastikan", "diperbuat", "diperbuatnya", "dipergunakan", "diperkirakan",
    "diperlihatkan", "diperlukan", "diperlukannya", "dipersoalkan", "dipertanyakan",
    "dipunyai", "diri", "dirinya", "disampaikan", "disebut", "disebutkan", "disebutkannya",
    "disini", "disinilah", "ditambahkan", "ditandaskan", "ditanya", "ditanyai",
    "ditanyakan", "ditegaskan", "ditujukan", "ditunjuk", "ditunjuki", "ditunjukkan",
    "ditunjukkannya", "ditunjuknya", "dituturkan", "dituturkannya", "diucapkan",
    "diucapkannya", "diungkapkan", "dong", "dua", "dulu", "empat", "enggak", "enggaknya",
    "entah", "entahlah", "guna", "gunakan", "hal", "hampir", "hanya", "hanyalah",
    "hari", "harus", "haruslah", "harusnya", "hendak", "hendaklah", "hendaknya",
    "hingga", "ia", "ialah", "ibarat", "ibaratkan", "ibaratnya", "ibu", "ikut",
    "ingat", "ingin", "inginkah", "inginkan", "ini", "inikah", "inilah", "itu",
    "itukah", "itulah", "jadi", "jadilah", "jadinya", "jangan", "jangankan", "janganlah",
    "jauh", "jawab", "jawaban", "jawabnya", "jelas", "jelaskan", "jelaslah", "jelasnya",
    "jika", "jikalau", "juga", "jumlah", "jumlahnya", "justru", "kala", "kalau",
    "kalaulah", "kalaupun", "kalian", "kami", "kamilah", "kamu", "kamulah", "kan",
    "kapan", "kapankah", "kapanpun", "karena", "karenanya", "kasus", "kata", "katakan",
    "katakanlah", "katanya", "ke", "keadaan", "kebetulan", "kecil", "kedua", "keduanya",
    "keinginan", "kelak", "kelihatan", "kelihatannya", "keluar", "kembali", "kemudian",
    "kemungkinan", "kemungkinannya", "kenapa", "kepada", "kepadanya", "kesampaian",
    "keseluruhan", "keseluruhannya", "keterlaluan", "ketika", "khususnya", "kini",
    "kinilah", "kira", "kiranya", "kita", "kitalah", "kok", "kurang", "lagi", "lagian",
    "lah", "lain", "lainnya", "lalu", "lama", "lamanya", "lanjut", "lanjutnya",
    "lebih", "lewat", "lima", "luar", "macam", "maka", "makanya", "makin", "malah",
    "malahan", "mampu", "mampukah", "mana", "manakala", "manalagi", "masa", "masalah",
    "masalahnya", "masih", "masihkah", "masing", "mau", "maupun", "melainkan",
    "melakukan", "melalui", "melihat", "melihatnya", "memang", "memastikan", "memberi",
    "memberikan", "membuat", "memerlukan", "memihak", "meminta", "memintakan",
    "memisalkan", "memperbuat", "mempergunakan", "memperkirakan", "memperlihatkan",
    "mempersiapkan", "mempersoalkan", "mempertanyakan", "mempunyai", "memulai",
    "memungkinkan", "menaiki", "menambahkan", "menandaskan", "menanti", "menantikan",
    "menanya", "menanyai", "menanyakan", "mendapat", "mendapatkan", "mendatang",
    "mendatangi", "mendatangkan", "menegaskan", "mengakhiri", "mengapa", "mengatakan",
    "mengatakannya", "mengenai", "mengerjakan", "mengetahui", "menggunakan",
    "menghendaki", "mengibaratkan", "mengibaratkannya", "mengingat", "mengingatkan",
    "menginginkan", "mengira", "mengucapkan", "mengucapkannya", "mengungkapkan",
    "menjadi", "menjawab", "menjelaskan", "menuju", "menunjuk", "menunjuki",
    "menunjukkan", "menunjuknya", "menurut", "menuturkan", "menyampaikan",
    "menyangkut", "menyatakan", "menyebutkan", "menyeluruh", "menyiapkan", "merasa",
    "mereka", "merekalah", "merupakan", "meski", "meskipun", "meyakini", "meyakinkan",
    "minta", "mirip", "misal", "misalkan", "misalnya", "mula", "mulai", "mulailah",
    "mulanya", "mungkin", "mungkinkah", "nah", "naik", "namun", "nanti", "nantinya",
    "nyaris", "nyatanya", "oleh", "olehnya", "pada", "padahal", "padanya", "pak",
    "paling", "panjang", "pantas", "para", "pasti", "pastilah", "penting", "pentingnya",
    "per", "percuma", "perlu", "perlukah", "perlunya", "pernah", "persoalan", "pertama",
    "pertanyaan", "pertanyakan", "pihak", "pihaknya", "pukul", "pula", "pun", "punya",
    "rasa", "rasanya", "rata", "rupanya", "saat", "saatnya", "saja", "sajalah",
    "saling", "sama", "sambil", "sampai", "sampaikan", "sana", "sangat", "sangatlah",
    "satu", "saya", "sayalah", "se", "sebab", "sebabnya", "sebagai", "sebagaimana",
    "sebagainya", "sebagian", "sebaik", "sebaiknya", "sebaliknya", "sebanyak",
    "sebegini", "sebegitu", "sebelum", "sebelumnya", "sebenarnya", "seberapa",
    "sebesar", "sebetulnya", "sebisanya", "sebuah", "sebut", "sebutlah", "sebutnya",
    "secara", "secukupnya", "sedang", "sedangkan", "sedemikian", "sedikit",
    "sedikitnya", "seenaknya", "segala", "segalanya", "segera", "seharusnya",
    "sehingga", "seingat", "sejak", "sejauh", "sejenak", "sejumlah", "sekadar",
    "sekadarnya", "sekali", "sekalian", "sekaligus", "sekalipun", "sekarang", "sekecil",
    "seketika", "sekiranya", "sekitar", "sekitarnya", "sekurang", "sekurangnya",
    "sela", "selagi", "selain", "selaku", "selalu", "selama", "selamanya",
    "selanjutnya", "seluruh", "seluruhnya", "semacam", "semakin", "semampu",
    "semampunya", "semasa", "semasih", "semata", "semau", "sementara", "semisal",
    "semisalnya", "sempat", "semua", "semuanya", "semula", "sendiri", "sendirian",
    "sendirinya", "seolah", "seorang", "sepanjang", "sepantasnya", "sepantasnyalah",
    "seperlunya", "seperti", "sepertinya", "sepihak", "sering", "seringnya", "serta",
    "serupa", "sesaat", "sesama", "sesampai", "sesegera", "sesekali", "seseorang",
    "sesuai", "sesuatu", "sesuatunya", "sesudah", "sesudahnya", "setelah", "setempat",
    "setengah", "seterusnya", "setiap", "setiba", "setibanya", "setidaknya",
    "setinggi", "seusai", "sewaktu", "siap", "siapa", "siapakah", "siapapun",
    "sini", "sinilah", "soal", "soalnya", "suatu", "sudah", "sudahkah", "sudahlah",
    "supaya", "tadi", "tadinya", "tahu", "tahun", "tak", "tambah", "tambahnya",
    "tampak", "tampaknya", "tandas", "tandasnya", "tanpa", "tanya", "tanyakan",
    "tanyanya", "tapi", "tegas", "tegasnya", "telah", "tempat", "tengah", "tentang",
    "tentu", "tentulah", "tentunya", "tepat", "terakhir", "terasa", "terbanyak",
    "terdahulu", "terdapat", "terdiri", "terhadap", "terhadapnya", "teringat",
    "terjadi", "terjadilah", "terjadinya", "terkira", "terlalu", "terlebih",
    "terlihat", "termasuk", "ternyata", "tersampaikan", "tersebut", "tersebutlah",
    "tertentu", "tertuju", "terus", "terutama", "tetap", "tetapi", "tiap", "tiba",
    "tidak", "tidakkah", "tidaklah", "tiga", "tinggi", "toh", "tunjuk", "turut",
    "tutur", "tuturnya", "ucap", "ucapnya", "ujar", "ujarnya", "umum", "umumnya",
    "ungkap", "ungkapnya", "untuk", "usah", "usai", "waduh", "wah", "wahai",
    "waktu", "waktunya", "walau", "walaupun", "wong", "yaitu", "yakin", "yakni", "yang",
})

_stemmer = StemmerFactory().create_stemmer()
_stem_cache: dict[str, str] = {}


def stem_id(word: str) -> str:
    s = _stem_cache.get(word)
    if s is None:
        s = _stemmer.stem(word)
        _stem_cache[word] = s
    return s


def preprocess(text: str) -> list[str]:
    """Lowercase -> token alfanumerik -> buang stopword ID & kata <2 huruf -> Sastrawi stem."""
    words = re.findall(r"[a-z0-9]+", str(text).lower())
    out: list[str] = []
    for w in words:
        if len(w) < 2 or w in ID_STOPWORDS:
            continue
        stemmed = stem_id(w)
        if len(stemmed) >= 2 and stemmed not in ID_STOPWORDS:
            out.append(stemmed)
    return out


def _top_k(scores: np.ndarray, ids: list[str], k: int, filter_positive: bool = True) -> list[tuple[str, float]]:
    if len(ids) == 0:
        return []
    k = min(k, len(ids))
    idx = np.argsort(-scores)[:k]
    if filter_positive:
        return [(ids[i], float(scores[i])) for i in idx if scores[i] > 0]
    return [(ids[i], float(scores[i])) for i in idx]


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    if mat.ndim == 1:
        norm = float(np.linalg.norm(mat))
        return mat / max(norm, 1e-12)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-12)


class _CachedSearch:
    """Cache top-CACHE_DEPTH hasil per query untuk menghindari komputasi ulang pada hybrid/rerank."""

    CACHE_DEPTH = 100
    CACHE_SIZE = 5000

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        if k > self.CACHE_DEPTH:
            return self._search(query, k)
        cache = self.__dict__.setdefault("_cache", OrderedDict())
        if query in cache:
            cache.move_to_end(query)
        else:
            cache[query] = self._search(query, self.CACHE_DEPTH)
            if len(cache) > self.CACHE_SIZE:
                cache.popitem(last=False)
        return cache[query][:k]


# ---------------------------------------------------------------- Kategori 1: Lexical / Sparse
class TfidfRetriever(_CachedSearch):
    def __init__(self, ids, texts):
        self.ids = list(ids)
        self.vectorizer = TfidfVectorizer(analyzer=preprocess, sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(texts)

    def _search(self, query: str, k: int):
        q = self.vectorizer.transform([query])
        scores = (self.matrix @ q.T).toarray().ravel()
        return _top_k(scores, self.ids, k)


class BM25OkapiRetriever(_CachedSearch):
    def __init__(self, ids, texts):
        self.ids = list(ids)
        self.bm25 = BM25Okapi([preprocess(t) for t in texts])

    def _search(self, query: str, k: int):
        return _top_k(self.bm25.get_scores(preprocess(query)), self.ids, k)


# Alias kompatibilitas
BM25Retriever = BM25OkapiRetriever


class BM25PlusRetriever(_CachedSearch):
    def __init__(self, ids, texts):
        self.ids = list(ids)
        self.bm25 = BM25Plus([preprocess(t) for t in texts])

    def _search(self, query: str, k: int):
        return _top_k(self.bm25.get_scores(preprocess(query)), self.ids, k)


# ---------------------------------------------------------------- Basis Dense / Vektor Tersimpan
class _DenseMatrixRetriever(_CachedSearch):
    """Retriever vektor cosine berbasis matriks .npy yang sudah dinormalisasi L2."""

    def __init__(
        self,
        corpus_name: str,
        ids,
        tag: str,
        encode_query_fn: Callable[[str], np.ndarray],
        filter_positive: bool = True,
    ):
        path = EMB_DIR / f"{corpus_name}_{tag}.npy"
        if not path.exists():
            raise FileNotFoundError(f"Vektor {path.name} belum dibuat. Jalankan scripts/build_indices_id.py.")
        self.ids = list(ids)
        self.vectors = np.load(path)
        if len(self.vectors) != len(self.ids):
            raise ValueError(
                f"{path.name} memiliki {len(self.vectors)} baris, sedangkan korpus {len(self.ids)} dokumen."
            )
        self._encode_query = encode_query_fn
        self._filter_positive = filter_positive

    def _search(self, query: str, k: int):
        q_vec = self._encode_query(query)
        if q_vec is None or float(np.linalg.norm(q_vec)) < 1e-9:
            return []
        q_vec = _l2_normalize(q_vec.astype(np.float32))
        scores = self.vectors @ q_vec
        return _top_k(scores, self.ids, k, filter_positive=self._filter_positive)


# ---------------------------------------------------------------- Kategori 2: Distributional & Neural Sparse
class Word2VecRetriever(_DenseMatrixRetriever):
    def __init__(self, corpus_name: str, ids):
        from gensim.models import Word2Vec

        model_path = EMB_DIR / f"w2v_{corpus_name}.model"
        idf_path = EMB_DIR / f"w2v_{corpus_name}_idf.json"
        if not model_path.exists() or not idf_path.exists():
            raise FileNotFoundError(f"Model Word2Vec {model_path.name} belum ada.")
        self.model = Word2Vec.load(str(model_path))
        self.idf: dict[str, float] = json.loads(idf_path.read_text(encoding="utf-8"))
        self.dim = self.model.vector_size
        super().__init__(corpus_name, ids, "w2v", self._encode_query_w2v, filter_positive=False)

    def _encode_query_w2v(self, query: str) -> np.ndarray:
        tokens = preprocess(query)
        vec = np.zeros(self.dim, dtype=np.float32)
        total_w = 0.0
        for tok in tokens:
            if tok in self.model.wv:
                w = float(self.idf.get(tok, 1.0))
                vec += w * self.model.wv[tok]
                total_w += w
        return vec / total_w if total_w > 0 else vec


class Doc2VecRetriever(_DenseMatrixRetriever):
    def __init__(self, corpus_name: str, ids):
        from gensim.models import Doc2Vec

        model_path = EMB_DIR / f"d2v_{corpus_name}.model"
        if not model_path.exists():
            raise FileNotFoundError(f"Model Doc2Vec {model_path.name} belum ada.")
        self.model = Doc2Vec.load(str(model_path))
        super().__init__(corpus_name, ids, "d2v", self._encode_query_d2v, filter_positive=False)

    def _encode_query_d2v(self, query: str) -> np.ndarray:
        tokens = preprocess(query)
        if not tokens:
            return np.zeros(self.model.vector_size, dtype=np.float32)
        return self.model.infer_vector(tokens, epochs=30).astype(np.float32)


_splade_bundle = None


def get_splade_model():
    global _splade_bundle
    if _splade_bundle is None:
        os.environ.setdefault("HF_HOME", str(HF_CACHE))
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(SPLADE_MODEL, cache_dir=str(HF_CACHE))
        dtype = torch.float16 if device == "cuda" else torch.float32
        model = AutoModelForMaskedLM.from_pretrained(
            SPLADE_MODEL, cache_dir=str(HF_CACHE), torch_dtype=dtype
        ).to(device)
        model.eval()
        _splade_bundle = (tokenizer, model, device)
    return _splade_bundle


def encode_splade_batch(texts: list[str], top_k_tokens: int = SPLADE_TOP_K_TOKENS) -> sp.csr_matrix:
    """Mengubah list teks menjadi matriks CSR L2-ternormalisasi berdimensi vocab SPLADE."""
    import torch

    tokenizer, model, device = get_splade_model()
    with torch.inference_mode():
        inputs = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        ).to(device)
        logits = model(**inputs).logits
        relu_log = torch.log1p(torch.relu(logits))
        mask = inputs["attention_mask"].unsqueeze(-1).to(relu_log.dtype)
        sparse_vecs = torch.max(relu_log * mask, dim=1).values  # (B, V)

        # Keep top-k non-zero activations per row for compact CSR storage
        k_keep = min(top_k_tokens, sparse_vecs.shape[1])
        vals, idx = torch.topk(sparse_vecs, k=k_keep, dim=1)
        vals_np = vals.float().cpu().numpy()
        idx_np = idx.cpu().numpy()

    rows, cols, data = [], [], []
    vocab_size = sparse_vecs.shape[1]
    for r_i in range(len(texts)):
        mask_nz = vals_np[r_i] > 1e-4
        c_arr = idx_np[r_i][mask_nz]
        v_arr = vals_np[r_i][mask_nz]
        if len(v_arr) > 0:
            norm = float(np.linalg.norm(v_arr))
            if norm > 1e-9:
                v_arr = v_arr / norm
        rows.extend([r_i] * len(c_arr))
        cols.extend(c_arr.tolist())
        data.extend(v_arr.tolist())
    return sp.csr_matrix((data, (rows, cols)), shape=(len(texts), vocab_size), dtype=np.float32)


class SpladeRetriever(_CachedSearch):
    def __init__(self, corpus_name: str, ids):
        path = EMB_DIR / f"{corpus_name}_splade.npz"
        if not path.exists():
            raise FileNotFoundError(f"Indeks SPLADE {path.name} belum ada. Jalankan scripts/build_indices_id.py.")
        self.ids = list(ids)
        self.matrix = sp.load_npz(path).tocsr()
        if self.matrix.shape[0] != len(self.ids):
            raise ValueError(f"{path.name} berisi {self.matrix.shape[0]} dokumen, korpus {len(self.ids)}.")
        get_splade_model()

    def _search(self, query: str, k: int):
        q_csr = encode_splade_batch([query])
        scores = (self.matrix @ q_csr.T).toarray().ravel()
        return _top_k(scores, self.ids, k, filter_positive=True)


# ---------------------------------------------------------------- Kategori 3: Dense Bi-Encoder Multilingual
_st_models: dict[str, object] = {}


def get_sentence_transformer(model_name: str):
    if model_name not in _st_models:
        os.environ.setdefault("HF_HOME", str(HF_CACHE))
        import torch
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        kwargs = {"torch_dtype": torch.float16} if device == "cuda" else {}
        model = SentenceTransformer(
            model_name,
            device=device,
            cache_folder=str(HF_CACHE),
            model_kwargs=kwargs,
        )
        _st_models[model_name] = model
    return _st_models[model_name]


class DenseE5Retriever(_DenseMatrixRetriever):
    def __init__(self, corpus_name: str, ids):
        self.model = get_sentence_transformer(E5_MODEL)
        super().__init__(corpus_name, ids, "e5-small", self._encode_query_e5)

    def _encode_query_e5(self, query: str) -> np.ndarray:
        vec = self.model.encode([E5_QUERY_PREFIX + query], normalize_embeddings=True, show_progress_bar=False)[0]
        return np.asarray(vec, dtype=np.float32)


class DenseNomicRetriever(_DenseMatrixRetriever):
    def __init__(self, corpus_name: str, ids):
        super().__init__(corpus_name, ids, "nomic-v2", self._encode_query_nomic)

    def _encode_query_nomic(self, query: str) -> np.ndarray:
        resp = ollama.embed(model=NOMIC_MODEL, input=[NOMIC_QUERY_PREFIX + query], truncate=True)
        vec = np.asarray(resp["embeddings"][0], dtype=np.float32)
        return _l2_normalize(vec)


# Alias kompatibilitas
DenseRetriever = DenseNomicRetriever


class DenseBgeM3Retriever(_DenseMatrixRetriever):
    def __init__(self, corpus_name: str, ids):
        self.model = get_sentence_transformer(BGEM3_MODEL)
        super().__init__(corpus_name, ids, "bge-m3", self._encode_query_bgem3)

    def _encode_query_bgem3(self, query: str) -> np.ndarray:
        vec = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        return np.asarray(vec, dtype=np.float32)


# ---------------------------------------------------------------- Kategori 4: Hybrid Fusion & Reranking
class HybridRRFRetriever(_CachedSearch):
    """Reciprocal Rank Fusion berbobot setara: skor = sum 1 / (RRF_K + rank)."""

    def __init__(self, retrievers: list, depth: int = HYBRID_DEPTH, rrf_k: int = RRF_K):
        self.retrievers = retrievers
        self.depth = depth
        self.rrf_k = rrf_k

    def _search(self, query: str, k: int):
        scores: dict[str, float] = {}
        fetch_k = max(self.depth, k)
        for retriever in self.retrievers:
            for rank, (doc_id, _) in enumerate(retriever.search(query, fetch_k), start=1):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (self.rrf_k + rank)
        return sorted(scores.items(), key=lambda item: -item[1])[:k]


# Alias kompatibilitas
HybridRetriever = HybridRRFRetriever


class WeightedHybridRetriever(_CachedSearch):
    """Weighted Reciprocal Rank Fusion: skor = sum weight_i / (RRF_K + rank_i)."""

    def __init__(self, retrievers: list, weights: list[float], depth: int = HYBRID_DEPTH, rrf_k: int = RRF_K):
        assert len(retrievers) == len(weights)
        self.retrievers = retrievers
        self.weights = [float(w) for w in weights]
        self.depth = depth
        self.rrf_k = rrf_k

    def _search(self, query: str, k: int):
        scores: dict[str, float] = {}
        fetch_k = max(self.depth, k)
        for retriever, w in zip(self.retrievers, self.weights):
            for rank, (doc_id, _) in enumerate(retriever.search(query, fetch_k), start=1):
                scores[doc_id] = scores.get(doc_id, 0.0) + w / (self.rrf_k + rank)
        return sorted(scores.items(), key=lambda item: -item[1])[:k]


_cross_encoder = None


def get_cross_encoder():
    global _cross_encoder
    if _cross_encoder is None:
        os.environ.setdefault("HF_HOME", str(HF_CACHE))
        import torch
        from sentence_transformers import CrossEncoder

        device = "cuda" if torch.cuda.is_available() else "cpu"
        kwargs = {"torch_dtype": torch.float16} if device == "cuda" else {}
        _cross_encoder = CrossEncoder(
            RERANK_MODEL,
            max_length=512,
            device=device,
            cache_folder=str(HF_CACHE),
            model_kwargs=kwargs,
        )
    return _cross_encoder


class RerankRetriever(_CachedSearch):
    """Dua tahap: ambil kandidat dari retriever dasar lalu urutkan ulang dengan Cross-Encoder multilingual."""

    def __init__(self, base, texts, depth: int = RERANK_DEPTH):
        self.base = base
        self.texts = texts
        self.depth = depth
        self.model = get_cross_encoder()

    def _search(self, query: str, k: int):
        candidates = [doc_id for doc_id, _ in self.base.search(query, max(self.depth, k))]
        if not candidates:
            return []
        pairs = [(query, str(self.texts[d])) for d in candidates]
        scores = self.model.predict(pairs, batch_size=32, show_progress_bar=False)
        order = np.argsort(-scores)[:k]
        return [(candidates[i], float(scores[i])) for i in order]


def release_gpu_models() -> None:
    """Bebaskan model SPLADE / SentenceTransformer / CrossEncoder dari VRAM (aman untuk 6GB)."""
    global _splade_bundle, _cross_encoder
    import gc

    _splade_bundle = None
    _cross_encoder = None
    _st_models.clear()
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
