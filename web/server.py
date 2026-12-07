"""Server FastAPI untuk AL-MIZAN v2: Platform Information Retrieval & RAG Pengetahuan Islami (100% Bahasa Indonesia)."""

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
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from islamqa_rag.config import BEST_RETRIEVER, DEFAULT_LLM, OUTPUTS_DIR
from islamqa_rag.data import load_corpora
from islamqa_rag.evaluation import GroundTruth, metrics as ir_metrics
from islamqa_rag.generator import (
    check_citations,
    detect_language,
    generate_web_answer,
    normalize_id,
    strip_thinking,
)
from islamqa_rag.pipeline import IslamQAChatbot, METHODS

WEB_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEB_DIR / "static"
SELECTED_MODELS_PATH = OUTPUTS_DIR / "selected_models.json"
STATS_PATH = OUTPUTS_DIR / "data_collection_stats.json"
CACHE_MAX_ENTRIES = 250

BOOKS: dict[str, str] = {
    "bukhari": "Sahih al-Bukhari",
    "nasai": "Sunan an-Nasa'i",
    "abudawud": "Sunan Abu Dawud",
    "ibnmajah": "Sunan Ibnu Majah",
    "tirmidhi": "Jami' at-Tirmidzi",
}

CURATED_DAILY_VERSES = ["41:33", "2:286", "94:5", "13:28", "3:159", "2:153", "49:13", "16:90"]
CURATED_DAILY_HADITHS = ["bukhari:1", "bukhari:6018", "bukhari:13", "bukhari:6116", "bukhari:52", "tirmidhi:1987"]

POPULAR_SUGGESTIONS: list[dict[str, str]] = [
    {"label": "Bunga Bank & Riba", "query": "Bagaimana hukum bunga bank dan riba dalam Islam?", "kategori": "Fiqih"},
    {"label": "Shalat Saat Safar", "query": "Keringanan menggabung waktu shalat ketika sedang bepergian jauh", "kategori": "Ibadah"},
    {"label": "Zakat Mal vs Sedekah", "query": "Ketika bulan suci tiba, manakah sedekah yang lebih afdal antara menunaikan kewajiban harta atau berbagi santapan untuk kaum duafa?", "kategori": "Fiqih"},
    {"label": "Syarat Taubat Nasuha", "query": "Apa saja rukun agar permohonan ampun kepada Sang Pencipta diterima?", "kategori": "Akhlak"},
    {"label": "Hak Suami Istri", "query": "Apa saja kewajiban timbal balik antara pasangan pria dan wanita dalam rumah tangga?", "kategori": "Keluarga"},
    {"label": "Menjaga Puasa", "query": "Tips memelihara kesempurnaan dan pahala saum saat berada di lingkungan penuh godaan?", "kategori": "Ibadah"},
]


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    k_quran: int = Field(default=5, ge=1, le=20)
    k_hadith: int = Field(default=5, ge=1, le=20)
    k_questions: int = Field(default=5, ge=1, le=20)


class RagStreamRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    lang: str | None = None
    cache_key: str | None = None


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
    return default if text.lower() in {"nan", "none", "null"} else text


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
    elif pct >= 48.0:
        label = "Relevan"
    else:
        label = "Terkait"
    return pct, label


def _truncate_word_safe(text: str, max_chars: int) -> str:
    text = " ".join(str(text or "").split()).strip()
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return (cut if len(cut) >= max_chars // 2 else text[:max_chars]) + "…"


def _extract_hadith_matan(text_id: str, text_ar: str) -> tuple[str, str]:
    """Ekstrak inti ucapan/matan hadis agar kartu 'Hadis Hari Ini' tidak terpotong di tengah sanad."""
    import re as _re

    tid = " ".join(str(text_id or "").split()).strip()
    tar = " ".join(str(text_ar or "").split()).strip()

    # Indonesian matan extraction:
    # 1) Cari teks tepat setelah penanda akhir sanad ('bersabda:', 'wasallam;', dll.)
    m_sanad = list(_re.finditer(
        r"(?:shallallahu\s+'alaihi\s+wasallam|bersabda|mengatakan)\s*[:;,]+\s*",
        tid,
        flags=_re.IGNORECASE,
    ))
    after_sanad = tid[m_sanad[-1].end():].strip() if m_sanad else ""
    if m_sanad and len(after_sanad) < 35 and len(m_sanad) >= 2:
        # Dialog singkat seperti bukhari:6116 -> ambil dari dialog pertama setelah 'wasallam'
        first_ws = _re.search(r"shallallahu\s+'alaihi\s+wasallam\s*[:;,]+\s*", tid, flags=_re.IGNORECASE)
        body_id = tid[first_ws.end():].strip() if first_ws else tid[m_sanad[0].end():].strip()
    elif after_sanad:
        body_id = after_sanad
    else:
        quoted_id = _re.findall(r'(?:^|[:;\s])"([^"]{20,})"', tid)
        body_id = quoted_id[-1] if quoted_id else tid

    # Rapikan tanda kutip yatim jika teks sumber terpotong tanpa penutup '"'
    body_id = body_id.strip()
    if body_id.count('"') == 1:
        body_id = body_id.replace('"', "").strip()
    elif body_id.startswith('"') and body_id.endswith('"') and body_id.count('"') == 2:
        body_id = body_id[1:-1].strip()
    clean_id = _truncate_word_safe(body_id, 190)

    # Arabic matan extraction: prefer balanced guillemet/quoted matan or text after 'قَالَ' / 'يَقُولُ'
    quoted_ar = _re.findall(r'(?:^|[:؛،\s])["«]([^"»]{12,})["»]', tar)
    if quoted_ar:
        clean_ar = _truncate_word_safe(quoted_ar[-1], 125)
    else:
        m_ar = list(_re.finditer(r'(?:يَقُولُ|قَالَ)\s*[:؛،"]*\s*', tar))
        candidate_ar = tar[m_ar[-1].end():].strip(' "«»') if m_ar else tar
        if len(candidate_ar) < 18 and len(m_ar) >= 2:
            candidate_ar = tar[m_ar[-2].end():].strip(' "«»')
        clean_ar = _truncate_word_safe(candidate_ar, 125)

    return clean_id, clean_ar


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
        "revelation_type": _clean_str(row.get("revelation_type")),
        "juz": _clean_int(row.get("juz")),
        "text_ar": _clean_str(row.get("text_ar")),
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


def load_model_metadata(corpora: dict[str, pd.DataFrame] | None = None) -> dict[str, Any]:
    stats_fallback = {}
    if STATS_PATH.exists():
        try:
            stats_fallback = json.loads(STATS_PATH.read_text(encoding="utf-8"))
        except Exception:
            stats_fallback = {}

    if corpora:
        cat_counts = corpora["islamqa"]["kategori"].value_counts().to_dict()
        corpus_stats = {
            "total": int(sum(len(df) for df in corpora.values())),
            "islamqa": int(len(corpora["islamqa"])),
            "quran": int(len(corpora["quran"])),
            "hadith": int(len(corpora["hadith"])),
            "categories": 11,
            "hadith_books": 5,
            "category_distribution": {str(k): int(v) for k, v in cat_counts.items()},
            "book_breakdown": stats_fallback.get("hadith", {}).get("book_breakdown", []),
        }
    else:
        summary = stats_fallback.get("summary", {})
        corpus_stats = {
            "total": int(summary.get("total_clean_documents", 36525)),
            "islamqa": int(summary.get("islamqa_clean", 5968)),
            "quran": int(summary.get("quran_clean", 6236)),
            "hadith": int(summary.get("hadith_clean", 24321)),
            "categories": 11,
            "hadith_books": 5,
            "category_distribution": stats_fallback.get("islamqa", {}).get("category_distribution", {}),
            "book_breakdown": stats_fallback.get("hadith", {}).get("book_breakdown", []),
        }

    if SELECTED_MODELS_PATH.exists():
        try:
            data = json.loads(SELECTED_MODELS_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("best_retriever", BEST_RETRIEVER)
                data.setdefault("best_llm", DEFAULT_LLM)
                data["corpus_stats"] = {**corpus_stats, **(data.get("corpus_stats") or {})}
                data["llm_benchmark_ready"] = bool(data.get("llm_benchmarks"))
                return data
        except (OSError, json.JSONDecodeError):
            pass

    return {
        "generated_at": None,
        "best_retriever": BEST_RETRIEVER,
        "best_retriever_label": "Nomic-Embed-v2-MoE (768-dim Dense)",
        "best_retriever_reason": "Peringkat #1 dari 12 metode retrieval pada 3 dataset Bahasa Indonesia.",
        "best_llm": DEFAULT_LLM,
        "best_llm_label": DEFAULT_LLM,
        "best_llm_lab": "Ollama Local",
        "best_llm_reason": "Menunggu hasil benchmark 5 model LLM selesai.",
        "corpus_stats": corpus_stats,
        "retrieval_benchmarks": [],
        "improving_ablation": [],
        "llm_benchmarks": [],
        "llm_benchmark_ready": False,
    }


def _make_cache_key(query: str, k_q: int, k_h: int, k_qa: int) -> str:
    raw = f"{query.strip().lower()}|{k_q}|{k_h}|{k_qa}"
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
    if best_retriever not in METHODS:
        best_retriever = BEST_RETRIEVER

    corpora = load_corpora()
    bot = IslamQAChatbot(best_retriever, corpora=corpora)
    gt = GroundTruth(corpora["islamqa"])

    # Precompute 114 surah index for fast browse
    qdf = corpora["quran"]
    surahs_meta = []
    for s_num, grp in qdf.groupby("surah", sort=True):
        first = grp.iloc[0]
        surahs_meta.append({
            "surah": int(s_num),
            "surah_name": _clean_str(first["surah_name"]),
            "revelation_type": _clean_str(first["revelation_type"]),
            "verse_count": int(len(grp)),
        })

    app.state.corpora = corpora
    app.state.bot = bot
    app.state.gt = gt
    app.state.surahs_meta = surahs_meta
    app.state.search_cache = OrderedDict()
    app.state.cache_lock = threading.Lock()
    yield
    app.state.search_cache.clear()


app = FastAPI(
    title="AL-MIZAN v2: Sistem Information Retrieval & RAG Pengetahuan Islami (Bahasa Indonesia)",
    version="2.0.0",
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
    gt: GroundTruth | None = getattr(request.app.state, "gt", None)
    test_questions = []
    if gt is not None:
        test_questions = gt.test_questions.to_dict(orient="records")

    categories = []
    if corpora and "islamqa" in corpora:
        vc = corpora["islamqa"]["kategori"].value_counts()
        categories = [{"name": str(k), "count": int(v)} for k, v in vc.items()]

    return {
        **meta,
        "books": BOOKS,
        "categories": categories,
        "suggestions": POPULAR_SUGGESTIONS,
        "test_questions": test_questions,
    }


@app.get("/api/daily")
def get_daily(request: Request, seed: int = Query(default=0, ge=0)) -> dict[str, Any]:
    corpora = getattr(request.app.state, "corpora", None)
    if not corpora:
        raise HTTPException(status_code=503, detail="Korpus belum dimuat.")

    qdf = corpora["quran"]
    hdf = corpora["hadith"]
    v_choices = [v for v in CURATED_DAILY_VERSES if v in qdf.index] or [qdf.index[0]]
    h_choices = [h for h in CURATED_DAILY_HADITHS if h in hdf.index] or [hdf.index[0]]

    v_id = v_choices[seed % len(v_choices)]
    h_id = h_choices[seed % len(h_choices)]

    v_row = qdf.loc[v_id].to_dict()
    h_row = hdf.loc[h_id].to_dict()
    hadith_item = _format_hadith_item(h_row)
    matan_id, matan_ar = _extract_hadith_matan(hadith_item["text_id"], hadith_item["text_ar"])
    hadith_item["matan_id"] = matan_id
    hadith_item["matan_ar"] = matan_ar
    return {
        "ayah": _format_quran_item(v_row),
        "hadith": hadith_item,
    }


@app.post("/api/search")
def search_endpoint(payload: SearchRequest, request: Request) -> dict[str, Any]:
    query = payload.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Pertanyaan tidak boleh kosong.")

    bot: IslamQAChatbot | None = getattr(request.app.state, "bot", None)
    gt: GroundTruth | None = getattr(request.app.state, "gt", None)
    if bot is None:
        raise HTTPException(status_code=503, detail="Mesin penelusuran masih dimuat.")

    t0 = time.perf_counter()
    corpora = getattr(request.app.state, "corpora", None)
    meta = load_model_metadata(corpora)
    active_llm = meta["best_llm"]
    lang = "id" if detect_language(query) == "id" else "id"

    try:
        dalil = bot.retrieve_dalil(query, k_quran=payload.k_quran, k_hadith=payload.k_hadith)
        q_res = bot.retrieve_questions(query, k=payload.k_questions)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Gagal menelusuri korpus (pastikan layanan Ollama aktif): {exc}",
        ) from exc

    raw_bundle = {
        "islamqa": q_res.get("islamqa", []),
        "quran": dalil.get("quran", []),
        "hadith": dalil.get("hadith", []),
        "search_query": query,
    }
    cache_key = _make_cache_key(query, payload.k_quran, payload.k_hadith, payload.k_questions)
    _cache_put(request.app, cache_key, raw_bundle)

    gt_eval = None
    if gt is not None:
        gt_hit = gt.find(query)
        if gt_hit is not None:
            q_ids = [str(r["doc_id"]) for r in raw_bundle["islamqa"]]
            qr_ids = [str(r["doc_id"]) for r in raw_bundle["quran"]]
            hr_ids = [str(r["doc_id"]) for r in raw_bundle["hadith"]]
            gt_eval = {
                "source": gt_hit["source"],
                "doc_id": gt_hit["doc_id"],
                "islamqa": ir_metrics(q_ids, gt_hit["islamqa"]),
                "quran": ir_metrics(qr_ids, gt_hit["quran"]) if gt_hit["quran"] else None,
                "hadith": ir_metrics(hr_ids, gt_hit["hadith"]) if gt_hit["hadith"] else None,
                "gt_quran_ids": gt_hit["quran"],
                "gt_hadith_ids": gt_hit["hadith"],
            }

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "query": query,
        "lang": lang,
        "cache_key": cache_key,
        "retriever": bot.method,
        "retriever_label": meta.get("best_retriever_label", bot.method),
        "llm_model": active_llm,
        "llm_label": meta.get("best_llm_label", active_llm),
        "elapsed_ms": elapsed_ms,
        "ground_truth": gt_eval,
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

    def event_stream():
        t0 = time.perf_counter()
        try:
            cached = _cache_get(request.app, payload.cache_key)
            if cached is None:
                dalil = bot.retrieve_dalil(query)
                q_res = bot.retrieve_questions(query)
                cached = {
                    "islamqa": q_res.get("islamqa", []),
                    "quran": dalil.get("quran", []),
                    "hadith": dalil.get("hadith", []),
                    "search_query": query,
                }
                cache_key = _make_cache_key(query, 5, 5, 5)
                _cache_put(request.app, cache_key, cached)

            sources = bot.sources_for_llm(cached, n=3)
            source_ids = [sid for sid, _ in sources]
            norm_to_orig = {normalize_id(sid): sid for sid in source_ids}

            chunks: list[str] = []
            for token in generate_web_answer(query, sources, model=active_llm, lang="id", stream=True):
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
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/browse/quran")
def browse_quran(
    request: Request,
    surah: int = Query(default=0, ge=0, le=114),
    q: str = Query(default="", max_length=200),
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=20, ge=1, le=50),
) -> dict[str, Any]:
    corpora = getattr(request.app.state, "corpora", None)
    surahs_meta = getattr(request.app.state, "surahs_meta", [])
    if not corpora:
        raise HTTPException(status_code=503, detail="Korpus belum dimuat.")

    q_clean = q.strip().lower()
    if surah == 0 and not q_clean:
        return {"mode": "surahs", "surahs": surahs_meta, "total": len(surahs_meta)}

    df = corpora["quran"]
    if surah >= 1:
        df = df[df["surah"] == surah]
    if q_clean:
        mask = (
            df["text_id"].str.lower().str.contains(q_clean, na=False, regex=False)
            | df["surah_name"].str.lower().str.contains(q_clean, na=False, regex=False)
        )
        df = df[mask]

    total = int(len(df))
    start = (page - 1) * limit
    slice_df = df.iloc[start : start + limit]
    items = [_format_quran_item(r.to_dict()) for _, r in slice_df.iterrows()]
    return {
        "mode": "verses",
        "surah": surah,
        "total": total,
        "page": page,
        "pages": max(1, math.ceil(total / limit)),
        "items": items,
        "surahs": surahs_meta,
    }


@app.get("/api/browse/hadith")
def browse_hadith(
    request: Request,
    book: str = Query(default="all", max_length=32),
    grade: str = Query(default="all", max_length=32),
    q: str = Query(default="", max_length=200),
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=12, ge=1, le=40),
) -> dict[str, Any]:
    corpora = getattr(request.app.state, "corpora", None)
    if not corpora:
        raise HTTPException(status_code=503, detail="Korpus belum dimuat.")

    df = corpora["hadith"]
    if book and book != "all":
        df = df[df["book"] == book]
    if grade and grade != "all":
        df = df[df["grade"] == grade]
    q_clean = q.strip().lower()
    if q_clean:
        mask = df["text_id"].str.lower().str.contains(q_clean, na=False, regex=False)
        df = df[mask]

    total = int(len(df))
    start = (page - 1) * limit
    slice_df = df.iloc[start : start + limit]
    items = [_format_hadith_item(r.to_dict()) for _, r in slice_df.iterrows()]
    return {
        "total": total,
        "page": page,
        "pages": max(1, math.ceil(total / limit)),
        "items": items,
    }


@app.get("/api/browse/qa")
def browse_qa(
    request: Request,
    kategori: str = Query(default="all", max_length=80),
    q: str = Query(default="", max_length=200),
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=10, ge=1, le=30),
) -> dict[str, Any]:
    corpora = getattr(request.app.state, "corpora", None)
    if not corpora:
        raise HTTPException(status_code=503, detail="Korpus belum dimuat.")

    df = corpora["islamqa"]
    if kategori and kategori != "all":
        df = df[df["kategori"] == kategori]
    q_clean = q.strip().lower()
    if q_clean:
        mask = (
            df["judul"].str.lower().str.contains(q_clean, na=False, regex=False)
            | df["pertanyaan"].str.lower().str.contains(q_clean, na=False, regex=False)
            | df["jawaban"].str.lower().str.contains(q_clean, na=False, regex=False)
        )
        df = df[mask]

    total = int(len(df))
    start = (page - 1) * limit
    slice_df = df.iloc[start : start + limit]
    items = [_format_question_item(r.to_dict()) for _, r in slice_df.iterrows()]
    return {
        "total": total,
        "page": page,
        "pages": max(1, math.ceil(total / limit)),
        "items": items,
    }
