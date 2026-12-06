"""Server FastAPI untuk AL-MIZAN: Islamic Knowledge & Scripture RAG."""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from islamqa_rag.config import BEST_RETRIEVER, DEFAULT_LLM, OUTPUTS_DIR
from islamqa_rag.data import load_corpora
from islamqa_rag.generator import (
    check_citations,
    detect_language,
    generate_web_answer,
    normalize_id,
    strip_thinking,
    translate_qa_to_indonesian,
    translate_query_for_search,
)
from islamqa_rag.pipeline import IslamQAChatbot

WEB_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEB_DIR / "static"
SELECTED_MODELS_PATH = OUTPUTS_DIR / "selected_models.json"
EVAL_RETRIEVAL_PATH = OUTPUTS_DIR / "eval_retrieval_metode.csv"
CACHE_MAX_ENTRIES = 200

BOOKS: dict[str, str] = {
    "bukhari": "Sahih al-Bukhari",
    "tirmidhi": "Jami' at-Tirmidhi",
    "abudawud": "Sunan Abu Dawud",
    "nasai": "Sunan an-Nasa'i",
    "ibnmajah": "Sunan Ibn Majah",
}

RETRIEVER_META: dict[str, dict[str, str]] = {
    "tfidf": {
        "label": "TF-IDF (Leksikal)",
        "type": "Leksikal (Sparse)",
        "notes": "Paling sederhana dan sangat cepat, namun lemah saat kata pertanyaan berbeda dari dokumen (parafrase).",
    },
    "bm25": {
        "label": "BM25 Okapi (Leksikal)",
        "type": "Leksikal (Sparse)",
        "notes": "Normalisasi panjang dokumen lebih baik dari TF-IDF, tetap bergantung pada kecocokan kata persis.",
    },
    "dense": {
        "label": "Dense (nomic-embed-text-v2-moe)",
        "type": "Semantik (Vektor 768-dim)",
        "notes": "Peringkat #1 keseluruhan: menangkap makna & sinonim dengan MRR Parafrase tertinggi (0.525) dan latensi ringan (~95 ms).",
    },
    "hybrid": {
        "label": "Hybrid (BM25 + Dense, RRF k=60)",
        "type": "Gabungan (RRF)",
        "notes": "Sedikit unggul pada hadis (MRR 0.073), namun bobot RRF setara membuat BM25 yang lemah menurunkan peringkat Dense di parafrase.",
    },
    "rerank": {
        "label": "Rerank (Hybrid + Cross-Encoder MiniLM)",
        "type": "Dua Tahap (Cross-Encoder)",
        "notes": "Memperbaiki Hybrid, tetapi tidak melampaui Dense karena kandidat awal dari Hybrid & biaya waktu CPU ~17x lebih lambat.",
    },
}

LLM_LABELS: dict[str, tuple[str, str]] = {
    "llama3.2:3b": ("Llama 3.2 3B Instruct", "Meta AI"),
    "qwen2.5:3b": ("Qwen 2.5 3B Instruct", "Alibaba Cloud"),
    "gemma3:4b": ("Gemma 3 4B Instruct", "Google DeepMind"),
    "phi3.5:3.8b": ("Phi-3.5 Mini 3.8B Instruct", "Microsoft"),
    "granite3.3:2b": ("Granite 3.3 2B Instruct", "IBM Research"),
}

DEFAULT_CORPUS_STATS: dict[str, int] = {
    "total": 48711,
    "islamqa": 15750,
    "quran": 6236,
    "hadith": 26725,
    "categories": 11,
    "hadith_books": 5,
}

FRIENDLY_SUGGESTIONS: list[dict[str, str]] = [
    {
        "query": "Bagaimana hukum bunga bank dan riba?",
        "lang": "id",
        "category": "Muamalah",
    },
    {
        "query": "Bolehkah ghibah sesuai fakta?",
        "lang": "id",
        "category": "Akhlak",
    },
    {
        "query": "Cara berbakti kepada orang tua dalam Islam",
        "lang": "id",
        "category": "Keluarga",
    },
    {
        "query": "What does envy mean in Islam?",
        "lang": "en",
        "category": "Heart & Soul",
    },
    {
        "query": "What rewards does Islam promise for patience during hardship?",
        "lang": "en",
        "category": "Character",
    },
]


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    k_quran: int = Field(default=5, ge=1, le=20)
    k_hadith: int = Field(default=5, ge=1, le=20)
    k_questions: int = Field(default=5, ge=1, le=20)


class RagStreamRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    lang: str | None = None
    translated_query: str | None = None
    cache_key: str | None = None


class TranslateQARequest(BaseModel):
    doc_id: str = Field(..., min_length=1, max_length=64)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return True
    return False


def _clean_str(value: Any, default: str = "") -> str:
    if _is_missing(value):
        return default
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null"}:
        return default
    return text


def _clean_int(value: Any, default: int = 0) -> int:
    if _is_missing(value):
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _clean_float(value: Any, default: float = 0.0) -> float:
    if _is_missing(value):
        return default
    try:
        num = float(value)
        return default if (math.isnan(num) or math.isinf(num)) else num
    except (TypeError, ValueError):
        return default


def _format_subkategori(row: dict[str, Any]) -> str:
    parts: list[str] = []
    seen: set[str] = set()
    for col in ("sub_1", "sub_2", "sub_3", "sub_4", "sub_5"):
        raw = _clean_str(row.get(col))
        if not raw or raw == "-":
            continue
        for seg in raw.split("|"):
            cleaned = seg.strip()
            if cleaned and cleaned != "-" and cleaned not in seen:
                seen.add(cleaned)
                parts.append(cleaned)
    return " › ".join(parts)


def _relevance_meta(score: float) -> tuple[float, str]:
    pct = round(max(0.0, min(1.0, score)) * 100.0, 1)
    if pct >= 65.0:
        label = "Sangat Relevan"
    elif pct >= 45.0:
        label = "Relevan"
    else:
        label = "Terkait"
    return pct, label


def _format_quran_item(row: dict[str, Any]) -> dict[str, Any]:
    doc_id = _clean_str(row.get("doc_id"))
    score = round(_clean_float(row.get("score")), 4)
    pct, rel_label = _relevance_meta(score)
    return {
        "source_id": f"QS {doc_id}",
        "doc_id": doc_id,
        "surah": _clean_int(row.get("surah")),
        "ayah": _clean_int(row.get("ayah")),
        "surah_name": _clean_str(row.get("surah_name")),
        "text_ar": _clean_str(row.get("text_ar")),
        "text_en": _clean_str(row.get("text_en")),
        "text_id": _clean_str(row.get("text_id")),
        "score": score,
        "similarity_pct": pct,
        "relevance_label": rel_label,
    }


def _format_hadith_item(row: dict[str, Any]) -> dict[str, Any]:
    doc_id = _clean_str(row.get("doc_id"))
    book = _clean_str(row.get("book"))
    grade_raw = _clean_str(row.get("grade"))
    grade = None if (not grade_raw or grade_raw == "-") else grade_raw
    score = round(_clean_float(row.get("score")), 4)
    pct, rel_label = _relevance_meta(score)
    return {
        "source_id": doc_id,
        "doc_id": doc_id,
        "book": book,
        "book_name": BOOKS.get(book, book.title() if book else "Hadis"),
        "number": _clean_int(row.get("number")),
        "grade": grade,
        "text_ar": _clean_str(row.get("text_ar")),
        "text_en": _clean_str(row.get("text_en")),
        "text_id": _clean_str(row.get("text_id")),
        "score": score,
        "similarity_pct": pct,
        "relevance_label": rel_label,
    }


def _format_question_item(row: dict[str, Any]) -> dict[str, Any]:
    doc_id = _clean_str(row.get("doc_id"))
    score = round(_clean_float(row.get("score")), 4)
    pct, rel_label = _relevance_meta(score)
    return {
        "source_id": f"QA-{doc_id}",
        "doc_id": doc_id,
        "url": _clean_str(row.get("url")),
        "kategori": _clean_str(row.get("kategori")),
        "subkategori": _format_subkategori(row),
        "judul": _clean_str(row.get("judul")),
        "pertanyaan": _clean_str(row.get("pertanyaan")),
        "jawaban": _clean_str(row.get("jawaban")),
        "score": score,
        "similarity_pct": pct,
        "relevance_label": rel_label,
    }


def _read_retrieval_benchmarks_from_csv() -> list[dict[str, Any]]:
    if not EVAL_RETRIEVAL_PATH.exists():
        return []
    df = pd.read_csv(EVAL_RETRIEVAL_PATH)
    lookup = {(str(r["tugas"]), str(r["metode"])): r for _, r in df.iterrows()}
    rows: list[dict[str, Any]] = []
    for method in ["dense", "rerank", "hybrid", "bm25", "tfidf"]:
        key_para = ("pertanyaan (parafrase)", method)
        key_asli = ("pertanyaan (asli)", method)
        key_ayat = ("ayat", method)
        key_had_all = ("hadis (semua)", method)
        key_had_ver = ("hadis (terverifikasi)", method)
        if key_para not in lookup or key_asli not in lookup:
            continue
        asli = lookup[key_asli]
        para = lookup[key_para]
        ayat = lookup.get(key_ayat, para)
        had_all = lookup.get(key_had_all, para)
        had_ver = lookup.get(key_had_ver, para)
        p5 = _clean_float(para.get("P@5"))
        r5 = _clean_float(para.get("R@5"))
        f1_5 = round((2 * p5 * r5 / (p5 + r5)) if (p5 + r5) else 0.0, 3)
        meta = RETRIEVER_META[method]
        rows.append({
            "method": method,
            "label": meta["label"],
            "type": meta["type"],
            "mrr_asli": round(_clean_float(asli.get("MRR")), 4),
            "mrr_parafrase": round(_clean_float(para.get("MRR")), 4),
            "hit5_parafrase": round(_clean_float(para.get("Hit@5")), 4),
            "f1_parafrase": f1_5,
            "mrr_ayat": round(_clean_float(ayat.get("MRR")), 4),
            "mrr_hadith_all": round(_clean_float(had_all.get("MRR")), 4),
            "mrr_hadith_verified": round(_clean_float(had_ver.get("MRR")), 4),
            "ms_total_parafrase": round(_clean_float(para.get("ms_total")), 1),
            "is_best": method == BEST_RETRIEVER,
            "notes": meta["notes"],
        })
    return rows


def load_model_metadata(corpora: dict[str, pd.DataFrame] | None = None) -> dict[str, Any]:
    """Membaca ulang outputs/selected_models.json secara dinamis atau fallback ke CSV + default."""
    corpus_stats = dict(DEFAULT_CORPUS_STATS)
    if corpora:
        corpus_stats["islamqa"] = len(corpora["islamqa"])
        corpus_stats["quran"] = len(corpora["quran"])
        corpus_stats["hadith"] = len(corpora["hadith"])
        corpus_stats["total"] = corpus_stats["islamqa"] + corpus_stats["quran"] + corpus_stats["hadith"]

    if SELECTED_MODELS_PATH.exists():
        try:
            data = json.loads(SELECTED_MODELS_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("best_retriever", BEST_RETRIEVER)
                data.setdefault("best_retriever_label", RETRIEVER_META.get(BEST_RETRIEVER, {}).get("label", BEST_RETRIEVER))
                data.setdefault("best_llm", DEFAULT_LLM)
                llm_label, llm_lab = LLM_LABELS.get(data["best_llm"], (data["best_llm"], "Ollama Local"))
                data.setdefault("best_llm_label", llm_label)
                data.setdefault("best_llm_lab", llm_lab)
                data.setdefault("corpus_stats", corpus_stats)
                data.setdefault("retrieval_benchmarks", _read_retrieval_benchmarks_from_csv())
                llm_list = data.get("llm_benchmarks") or []
                data["llm_benchmark_ready"] = len(llm_list) > 0
                return data
        except (OSError, json.JSONDecodeError):
            pass

    default_label, default_lab = LLM_LABELS.get(DEFAULT_LLM, (DEFAULT_LLM, "Meta AI"))
    return {
        "generated_at": None,
        "best_retriever": BEST_RETRIEVER,
        "best_retriever_label": RETRIEVER_META[BEST_RETRIEVER]["label"],
        "best_retriever_reason": (
            "Unggul di soal asli (MRR 1.000), soal parafrase (MRR 0.525, F1@5 0.213 — hampir 2x BM25), "
            "dan pencarian ayat Al-Qur'an (MRR 0.141), serta ~17x lebih cepat dari Rerank (94.7 ms vs 1616.7 ms)."
        ),
        "best_llm": DEFAULT_LLM,
        "best_llm_label": default_label,
        "best_llm_lab": default_lab,
        "best_llm_reason": (
            "Menggunakan model default aktif sambil menunggu hasil benchmark 5 model LLM selesai "
            "(outputs/selected_models.json)."
        ),
        "corpus_stats": corpus_stats,
        "retrieval_benchmarks": _read_retrieval_benchmarks_from_csv(),
        "llm_benchmarks": [],
        "llm_benchmark_ready": False,
    }


def _make_cache_key(search_query: str, k_quran: int, k_hadith: int, k_questions: int) -> str:
    raw = f"{search_query.strip().lower()}|{k_quran}|{k_hadith}|{k_questions}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _cache_put(app: FastAPI, key: str, value: dict[str, Any]) -> None:
    lock: threading.Lock = app.state.cache_lock
    cache: OrderedDict[str, dict[str, Any]] = app.state.search_cache
    with lock:
        if key in cache:
            cache.move_to_end(key)
        cache[key] = value
        while len(cache) > CACHE_MAX_ENTRIES:
            cache.popitem(last=False)


def _cache_get(app: FastAPI, key: str | None) -> dict[str, Any] | None:
    if not key:
        return None
    lock: threading.Lock = app.state.cache_lock
    cache: OrderedDict[str, dict[str, Any]] = app.state.search_cache
    with lock:
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    meta = load_model_metadata()
    best_retriever = meta.get("best_retriever", BEST_RETRIEVER)
    if best_retriever not in {"tfidf", "bm25", "dense", "hybrid", "rerank"}:
        best_retriever = BEST_RETRIEVER

    corpora = load_corpora()
    bot = IslamQAChatbot(best_retriever, corpora=corpora)

    app.state.corpora = corpora
    app.state.bot = bot
    app.state.search_cache = OrderedDict()
    app.state.qa_trans_cache = OrderedDict()
    app.state.cache_lock = threading.Lock()
    yield
    app.state.search_cache.clear()
    app.state.qa_trans_cache.clear()


app = FastAPI(
    title="AL-MIZAN: Islamic Knowledge & Scripture RAG",
    version="1.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def read_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Halaman utama web/static/index.html belum tersedia.")
    return FileResponse(index_path)


@app.get("/api/health")
def health(request: Request) -> dict[str, Any]:
    corpora = getattr(request.app.state, "corpora", None)
    meta = load_model_metadata(corpora)
    corpus_stats = meta["corpus_stats"]
    return {
        "status": "ok",
        "best_retriever": meta["best_retriever"],
        "best_llm": meta["best_llm"],
        "corpus_documents": corpus_stats["total"],
        "corpus_stats": corpus_stats,
        "llm_benchmark_ready": meta.get("llm_benchmark_ready", False),
    }


@app.get("/api/meta")
def get_meta(request: Request) -> dict[str, Any]:
    corpora = getattr(request.app.state, "corpora", None)
    meta = load_model_metadata(corpora)
    return {
        **meta,
        "books": BOOKS,
        "suggestions": FRIENDLY_SUGGESTIONS,
    }


@app.post("/api/search")
def search_endpoint(payload: SearchRequest, request: Request) -> dict[str, Any]:
    query = payload.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Pertanyaan tidak boleh kosong.")

    bot: IslamQAChatbot | None = getattr(request.app.state, "bot", None)
    if bot is None:
        raise HTTPException(status_code=503, detail="Mesin penelusuran masih dimuat.")

    t0 = time.perf_counter()
    corpora = getattr(request.app.state, "corpora", None)
    meta = load_model_metadata(corpora)
    active_llm = meta["best_llm"]
    lang = detect_language(query)

    translated_query: str | None = None
    search_query = query
    if lang == "id":
        candidate = translate_query_for_search(query, active_llm)
        if candidate and candidate.strip().lower() != query.lower():
            translated_query = candidate
            search_query = candidate

    try:
        dalil = bot.retrieve_dalil(search_query, k_quran=payload.k_quran, k_hadith=payload.k_hadith)
        q_res = bot.retrieve_questions(search_query, k=payload.k_questions)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Gagal menelusuri korpus (pastikan layanan Ollama aktif): {exc}",
        ) from exc

    raw_bundle = {
        "islamqa": q_res.get("islamqa", []),
        "quran": dalil.get("quran", []),
        "hadith": dalil.get("hadith", []),
        "search_query": search_query,
    }
    cache_key = _make_cache_key(search_query, payload.k_quran, payload.k_hadith, payload.k_questions)
    _cache_put(request.app, cache_key, raw_bundle)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "query": query,
        "lang": lang,
        "translated_query": translated_query,
        "search_query": search_query,
        "cache_key": cache_key,
        "retriever": bot.method,
        "retriever_label": meta.get("best_retriever_label", bot.method),
        "llm_model": active_llm,
        "llm_label": meta.get("best_llm_label", active_llm),
        "elapsed_ms": elapsed_ms,
        "quran": [_format_quran_item(r) for r in raw_bundle["quran"]],
        "hadith": [_format_hadith_item(r) for r in raw_bundle["hadith"]],
        "questions": [_format_question_item(r) for r in raw_bundle["islamqa"]],
    }


@app.post("/api/rag/stream")
def rag_stream_endpoint(payload: RagStreamRequest, request: Request):
    query = payload.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Pertanyaan tidak boleh kosong.")

    bot: IslamQAChatbot | None = getattr(request.app.state, "bot", None)
    if bot is None:
        raise HTTPException(status_code=503, detail="Mesin penelusuran masih dimuat.")

    corpora = getattr(request.app.state, "corpora", None)
    meta = load_model_metadata(corpora)
    active_llm = meta["best_llm"]
    active_llm_label = meta.get("best_llm_label", active_llm)
    lang = payload.lang if payload.lang in ("id", "en") else detect_language(query)

    def event_stream():
        t0 = time.perf_counter()
        try:
            cached = _cache_get(request.app, payload.cache_key)
            if cached is None:
                search_query = (payload.translated_query or "").strip()
                if not search_query:
                    search_query = translate_query_for_search(query, active_llm) if lang == "id" else query
                dalil = bot.retrieve_dalil(search_query)
                q_res = bot.retrieve_questions(search_query)
                cached = {
                    "islamqa": q_res.get("islamqa", []),
                    "quran": dalil.get("quran", []),
                    "hadith": dalil.get("hadith", []),
                    "search_query": search_query,
                }
                cache_key = _make_cache_key(search_query, 5, 5, 5)
                _cache_put(request.app, cache_key, cached)

            sources = bot.sources_for_llm(
                {
                    "islamqa": cached.get("islamqa", []),
                    "quran": cached.get("quran", []),
                    "hadith": cached.get("hadith", []),
                },
                n=3,
            )
            source_ids = [sid for sid, _ in sources]
            norm_to_orig = {normalize_id(sid): sid for sid in source_ids}

            chunks: list[str] = []
            for token in generate_web_answer(query, sources, model=active_llm, lang=lang, stream=True):
                chunks.append(token)
                yield f"data: {json.dumps({'type': 'token', 'text': token}, ensure_ascii=False)}\n\n"

            full_answer = strip_thinking("".join(chunks))
            valid_norm, invalid = check_citations(full_answer, source_ids)
            valid_citations = [norm_to_orig.get(v, v) for v in valid_norm]
            elapsed_s = round(time.perf_counter() - t0, 2)

            done_payload = {
                "type": "done",
                "answer": full_answer,
                "valid_citations": valid_citations,
                "invalid_citations": invalid,
                "source_ids": source_ids,
                "llm_model": active_llm,
                "llm_label": active_llm_label,
                "elapsed_s": elapsed_s,
            }
            yield f"data: {json.dumps(done_payload, ensure_ascii=False)}\n\n"
        except Exception as exc:
            err_payload = {
                "type": "error",
                "message": f"Gagal menyusun ringkasan AI via Ollama ({active_llm}): {exc}",
            }
            yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/translate-qa")
def translate_qa_endpoint(payload: TranslateQARequest, request: Request) -> dict[str, Any]:
    doc_id = payload.doc_id.strip()
    corpora = getattr(request.app.state, "corpora", None)
    if not corpora or "islamqa" not in corpora:
        raise HTTPException(status_code=503, detail="Korpus belum dimuat.")

    df = corpora["islamqa"]
    if doc_id not in df.index:
        raise HTTPException(status_code=404, detail=f"Dokumen QA-{doc_id} tidak ditemukan.")

    lock: threading.Lock = request.app.state.cache_lock
    trans_cache: OrderedDict[str, dict[str, Any]] = request.app.state.qa_trans_cache
    with lock:
        if doc_id in trans_cache:
            trans_cache.move_to_end(doc_id)
            return trans_cache[doc_id]

    meta = load_model_metadata(corpora)
    active_llm = meta["best_llm"]
    row = df.loc[doc_id]
    try:
        translated = translate_qa_to_indonesian(
            title=_clean_str(row.get("judul")),
            question=_clean_str(row.get("pertanyaan")),
            answer=_clean_str(row.get("jawaban")),
            model=active_llm,
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Gagal menerjemahkan via Ollama ({active_llm}): {exc}") from exc

    result = {
        "doc_id": doc_id,
        "judul_id": translated["judul_id"],
        "pertanyaan_id": translated["pertanyaan_id"],
        "jawaban_id": translated["jawaban_id"],
        "llm_model": active_llm,
    }
    with lock:
        trans_cache[doc_id] = result
        while len(trans_cache) > CACHE_MAX_ENTRIES:
            trans_cache.popitem(last=False)
    return result
