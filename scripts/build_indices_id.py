"""Membangun dan menyimpan seluruh indeks/vektor 3 korpus Bahasa Indonesia ke embeddings/:
- word2vec  : gensim Word2Vec berbobot TF-IDF (200-dim)
- doc2vec   : gensim Doc2Vec PV-DBOW (200-dim)
- splade    : opensearch-neural-sparse-encoding-multilingual-v1 (CSR sparse)
- e5_small  : intfloat/multilingual-e5-small (384-dim)
- nomic_v2  : nomic-embed-text-v2-moe via Ollama (768-dim)
- bge_m3    : BAAI/bge-m3 (1024-dim)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import ollama
import scipy.sparse as sp
from gensim.models import Doc2Vec, Word2Vec
from gensim.models.doc2vec import TaggedDocument

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from islamqa_rag.config import (
    BGEM3_MODEL,
    E5_DOC_PREFIX,
    E5_MODEL,
    EMB_DIR,
    HF_CACHE,
    NOMIC_DOC_PREFIX,
    NOMIC_MODEL,
    OUTPUTS_DIR,
    SPLADE_MODEL,
    SPLADE_TOP_K_TOKENS,
)
from islamqa_rag.data import load_corpora
from islamqa_rag.retrievers import _l2_normalize, preprocess

os.environ.setdefault("HF_HOME", str(HF_CACHE))

STALE_V1_FILES = [
    "hadith_nomic-embed-text-v2-moe.npy",
    "islamqa_nomic-embed-text-v2-moe.npy",
    "quran_nomic-embed-text-v2-moe.npy",
]


def remove_stale_v1() -> None:
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    for fname in STALE_V1_FILES:
        p = EMB_DIR / fname
        if p.exists():
            p.unlink()
            print(f"[Cleanup] Menghapus file v1 lama: {p.name}")


def free_torch_vram() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def validate_npy(path: Path, expected_rows: int) -> bool:
    if not path.exists():
        return False
    arr = np.load(path, mmap_mode="r")
    if arr.shape[0] != expected_rows:
        return False
    return not bool(np.isnan(arr).any() or np.isinf(arr).any())


def build_word2vec(corpora: dict, force: bool = False) -> dict:
    timings = {}
    for cname, df in corpora.items():
        npy_path = EMB_DIR / f"{cname}_w2v.npy"
        model_path = EMB_DIR / f"w2v_{cname}.model"
        idf_path = EMB_DIR / f"w2v_{cname}_idf.json"
        if not force and validate_npy(npy_path, len(df)) and model_path.exists() and idf_path.exists():
            print(f"[Word2Vec] Skip {cname} (sudah valid)")
            continue
        t0 = time.time()
        print(f"[Word2Vec] Tokenizing & training {cname} ({len(df)} docs)...")
        docs_toks = [preprocess(t) for t in df["search_text"].tolist()]
        model = Word2Vec(
            sentences=docs_toks,
            vector_size=200,
            window=5,
            min_count=2,
            sg=1,
            workers=4,
            epochs=15,
            seed=42,
        )
        n_docs = len(docs_toks)
        df_freq: Counter[str] = Counter()
        for toks in docs_toks:
            df_freq.update(set(toks))
        idf = {tok: math.log((n_docs + 1) / (cnt + 1)) + 1.0 for tok, cnt in df_freq.items()}

        vecs = np.zeros((n_docs, 200), dtype=np.float32)
        for i, toks in enumerate(docs_toks):
            v = np.zeros(200, dtype=np.float32)
            tw = 0.0
            for tok in toks:
                if tok in model.wv:
                    w = idf.get(tok, 1.0)
                    v += w * model.wv[tok]
                    tw += w
            if tw > 0:
                vecs[i] = _l2_normalize(v / tw)
        model.save(str(model_path))
        idf_path.write_text(json.dumps(idf, ensure_ascii=False), encoding="utf-8")
        np.save(npy_path, vecs)
        timings[cname] = round(time.time() - t0, 2)
        print(f"[Word2Vec] Selesai {cname} dalam {timings[cname]}s")
    return timings


def build_doc2vec(corpora: dict, force: bool = False) -> dict:
    timings = {}
    for cname, df in corpora.items():
        npy_path = EMB_DIR / f"{cname}_d2v.npy"
        model_path = EMB_DIR / f"d2v_{cname}.model"
        if not force and validate_npy(npy_path, len(df)) and model_path.exists():
            print(f"[Doc2Vec] Skip {cname} (sudah valid)")
            continue
        t0 = time.time()
        print(f"[Doc2Vec] Tokenizing & training PV-DBOW {cname} ({len(df)} docs)...")
        docs_toks = [preprocess(t) for t in df["search_text"].tolist()]
        tagged = [TaggedDocument(words=toks if toks else ["kosong"], tags=[i]) for i, toks in enumerate(docs_toks)]
        model = Doc2Vec(
            documents=tagged,
            vector_size=200,
            dm=0,
            dbow_words=1,
            window=5,
            min_count=2,
            workers=4,
            epochs=25,
            seed=42,
        )
        vecs = np.vstack([model.dv[i] for i in range(len(tagged))]).astype(np.float32)
        vecs = _l2_normalize(vecs)
        model.save(str(model_path))
        np.save(npy_path, vecs)
        timings[cname] = round(time.time() - t0, 2)
        print(f"[Doc2Vec] Selesai {cname} dalam {timings[cname]}s")
    return timings


def build_splade(corpora: dict, force: bool = False) -> dict:
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    timings = {}
    need_any = any(
        force or not (EMB_DIR / f"{cname}_splade.npz").exists()
        for cname in corpora
    )
    if not need_any:
        print("[SPLADE] Semua indeks sudah ada, skip.")
        return timings

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"[SPLADE] Memuat {SPLADE_MODEL} di {device} ({dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(SPLADE_MODEL, cache_dir=str(HF_CACHE))
    model = AutoModelForMaskedLM.from_pretrained(
        SPLADE_MODEL, cache_dir=str(HF_CACHE), torch_dtype=dtype
    ).to(device)
    model.eval()

    # Sanity check 5 sample Indonesian sentences
    samples = [
        "Bagaimana hukum bunga bank dan riba dalam Islam?",
        "Shalat jamak qasar ketika sedang safar perjalanan jauh.",
        "Kewajiban membayar zakat fitrah dan zakat mal.",
        "Larangan durhaka kepada kedua orang tua.",
        "Keutamaan sabar saat tertimpa musibah dan cobaan.",
    ]
    with torch.inference_mode():
        inp = tokenizer(samples, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
        logits = model(**inp).logits
        relu_log = torch.log1p(torch.relu(logits))
        mask = inp["attention_mask"].unsqueeze(-1).to(relu_log.dtype)
        sv = torch.max(relu_log * mask, dim=1).values
        print("[SPLADE Sanity Check] Sampel aktivasi token Indonesia:")
        for s_i, s_txt in enumerate(samples):
            vals, idxs = torch.topk(sv[s_i], k=8)
            toks = tokenizer.convert_ids_to_tokens(idxs.tolist())
            pairs = [(t, round(float(v), 2)) for t, v in zip(toks, vals.tolist()) if v > 0]
            print(f"  '{s_txt[:42]}...' -> {pairs}")
            if not pairs:
                raise RuntimeError("SPLADE menghasilkan vektor nol pada teks Indonesia! Hentikan dan laporkan.")

    batch_size = 16 if device == "cuda" else 8
    for cname, df in corpora.items():
        npz_path = EMB_DIR / f"{cname}_splade.npz"
        if not force and npz_path.exists():
            mat = sp.load_npz(npz_path)
            if mat.shape[0] == len(df):
                print(f"[SPLADE] Skip {cname} (sudah valid)")
                continue

        t0 = time.time()
        texts = df["search_text"].tolist()
        print(f"[SPLADE] Encoding {cname} ({len(texts)} docs, bs={batch_size})...")
        rows, cols, data = [], [], []
        vocab_size = None
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            with torch.inference_mode():
                inputs = tokenizer(
                    batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=256
                ).to(device)
                logits = model(**inputs).logits
                relu_log = torch.log1p(torch.relu(logits))
                mask = inputs["attention_mask"].unsqueeze(-1).to(relu_log.dtype)
                sparse_vecs = torch.max(relu_log * mask, dim=1).values
                vocab_size = sparse_vecs.shape[1]
                vals, idx = torch.topk(sparse_vecs, k=min(SPLADE_TOP_K_TOKENS, vocab_size), dim=1)
                vals_np = vals.float().cpu().numpy()
                idx_np = idx.cpu().numpy()

            for b_i in range(len(batch_texts)):
                doc_idx = start + b_i
                nz = vals_np[b_i] > 1e-4
                c_arr = idx_np[b_i][nz]
                v_arr = vals_np[b_i][nz]
                if len(v_arr) > 0:
                    norm = float(np.linalg.norm(v_arr))
                    if norm > 1e-9:
                        v_arr = v_arr / norm
                rows.extend([doc_idx] * len(c_arr))
                cols.extend(c_arr.tolist())
                data.extend(v_arr.tolist())
            if (start // batch_size) % 100 == 0 and start > 0:
                print(f"  [SPLADE {cname}] {start}/{len(texts)} ({time.time()-t0:.1f}s)")

        csr = sp.csr_matrix((data, (rows, cols)), shape=(len(texts), vocab_size), dtype=np.float32)
        sp.save_npz(npz_path, csr)
        timings[cname] = round(time.time() - t0, 2)
        print(f"[SPLADE] Selesai {cname} dalam {timings[cname]}s (nnz={csr.nnz})")

    del model, tokenizer
    free_torch_vram()
    return timings


def build_st_dense(model_name: str, tag: str, prefix: str, batch_size: int, corpora: dict, force: bool = False) -> dict:
    import torch
    from sentence_transformers import SentenceTransformer

    timings = {}
    need_any = any(not validate_npy(EMB_DIR / f"{cname}_{tag}.npy", len(df)) or force for cname, df in corpora.items())
    if not need_any:
        print(f"[{tag}] Semua embedding sudah valid, skip.")
        return timings

    device = "cuda" if torch.cuda.is_available() else "cpu"
    kwargs = {"torch_dtype": torch.float16} if device == "cuda" else {}
    print(f"[{tag}] Memuat {model_name} di {device}...")
    model = SentenceTransformer(model_name, device=device, cache_folder=str(HF_CACHE), model_kwargs=kwargs)
    model.max_seq_length = 512

    for cname, df in corpora.items():
        npy_path = EMB_DIR / f"{cname}_{tag}.npy"
        if not force and validate_npy(npy_path, len(df)):
            print(f"[{tag}] Skip {cname} (sudah valid)")
            continue
        t0 = time.time()
        texts = [prefix + t for t in df["search_text"].tolist()] if prefix else df["search_text"].tolist()
        print(f"[{tag}] Encoding {cname} ({len(texts)} docs, bs={batch_size})...")
        vecs = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        vecs = np.asarray(vecs, dtype=np.float32)
        vecs = _l2_normalize(vecs)
        assert not (np.isnan(vecs).any() or np.isinf(vecs).any()), f"NaN/Inf pada {cname}_{tag}"
        np.save(npy_path, vecs)
        timings[cname] = round(time.time() - t0, 2)
        print(f"[{tag}] Selesai {cname} shape={vecs.shape} dalam {timings[cname]}s")

    del model
    free_torch_vram()
    return timings


def build_nomic_v2(corpora: dict, force: bool = False) -> dict:
    timings = {}
    for cname, df in corpora.items():
        npy_path = EMB_DIR / f"{cname}_nomic-v2.npy"
        if not force and validate_npy(npy_path, len(df)):
            print(f"[nomic-v2] Skip {cname} (sudah valid)")
            continue
        t0 = time.time()
        texts = df["search_text"].tolist()
        print(f"[nomic-v2] Encoding {cname} ({len(texts)} docs via Ollama)...")
        vecs_list = []
        bs = 32
        for start in range(0, len(texts), bs):
            batch = [NOMIC_DOC_PREFIX + str(t)[:2500] for t in texts[start : start + bs]]
            resp = ollama.embed(model=NOMIC_MODEL, input=batch, truncate=True, keep_alive="5m")
            vecs_list.extend(resp["embeddings"])
            if (start // bs) % 100 == 0 and start > 0:
                print(f"  [nomic-v2 {cname}] {start}/{len(texts)} ({time.time()-t0:.1f}s)")
        vecs = _l2_normalize(np.asarray(vecs_list, dtype=np.float32))
        assert vecs.shape[0] == len(df)
        assert not (np.isnan(vecs).any() or np.isinf(vecs).any())
        np.save(npy_path, vecs)
        timings[cname] = round(time.time() - t0, 2)
        print(f"[nomic-v2] Selesai {cname} shape={vecs.shape} dalam {timings[cname]}s")

    # Release VRAM from Ollama embedding model
    try:
        ollama.embed(model=NOMIC_MODEL, input=["done"], keep_alive=0)
    except Exception:
        pass
    return timings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        default="word2vec,doc2vec,splade,e5_small,nomic_v2,bge_m3",
        help="Daftar model dipisah koma",
    )
    parser.add_argument("--force", action="store_true", help="Bangun ulang meski sudah ada")
    parser.add_argument("--no-clean", action="store_true", help="Jangan hapus file v1 lama")
    args = parser.parse_args()

    if not args.no_clean:
        remove_stale_v1()

    corpora = load_corpora()
    selected = [m.strip() for m in args.models.split(",") if m.strip()]
    build_stats_path = OUTPUTS_DIR / "index_build_stats.json"
    all_stats = {}
    if build_stats_path.exists():
        try:
            all_stats = json.loads(build_stats_path.read_text(encoding="utf-8"))
        except Exception:
            all_stats = {}

    if "word2vec" in selected:
        all_stats["word2vec"] = build_word2vec(corpora, force=args.force)
    if "doc2vec" in selected:
        all_stats["doc2vec"] = build_doc2vec(corpora, force=args.force)
    if "splade" in selected:
        all_stats["splade"] = build_splade(corpora, force=args.force)
    if "e5_small" in selected:
        all_stats["e5_small"] = build_st_dense(
            E5_MODEL, "e5-small", E5_DOC_PREFIX, batch_size=32, corpora=corpora, force=args.force
        )
    if "nomic_v2" in selected:
        all_stats["nomic_v2"] = build_nomic_v2(corpora, force=args.force)
    if "bge_m3" in selected:
        all_stats["bge_m3"] = build_st_dense(
            BGEM3_MODEL, "bge-m3", "", batch_size=12, corpora=corpora, force=args.force
        )

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    build_stats_path.write_text(json.dumps(all_stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== Semua indeks terpilih selesai dibangun ===")


if __name__ == "__main__":
    main()
