"""Benchmark 5 Model LLM Lokal (Ollama) pada Dataset 100% Bahasa Indonesia (AL-MIZAN v2).

Menjalankan:
1. Mengambil konteks identik Top-3 IslamQA + Top-3 Al-Qur'an + Top-3 Hadis Bahasa Indonesia
   memakai retriever terbaik (`nomic_v2`, Composite 0.3543) untuk seluruh 30 soal uji parafrase (`P01`-`P30`).
2. Mengevaluasi 5 model LLM open-weight (gemma3:4b, llama3.2:3b, qwen2.5:3b, phi3.5:3.8b, granite3.3:2b)
   secara sekuensial di GPU (unload keep_alive=0 antar model).
3. Menghitung metrik objektif & menyimpan:
   - outputs/eval_llm_detail.csv
   - outputs/eval_llm_metode.csv
   - outputs/eval_llm_metode.png
   - outputs/selected_models.json (lengkap 12 IR + Improving Ablation + 5 LLM + Corpus Stats)
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import ollama
import pandas as pd
from rouge_score import rouge_scorer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from islamqa_rag.config import DATA_DIR, LLM_OPTIONS, N_CONTEXT, NOMIC_MODEL, OUTPUTS_DIR
from islamqa_rag.data import load_corpora
from islamqa_rag.generator import SYSTEM_PROMPT, build_prompt, check_citations, strip_thinking
from islamqa_rag.pipeline import IslamQAChatbot, shorten
from islamqa_rag.retrievers import _l2_normalize

BEST_RETRIEVER_KEY = "nomic_v2"

LLM_SPECS = [
    {"model": "gemma3:4b", "display_name": "Gemma 3 4B Instruct", "lab": "Google DeepMind", "params": "4.0B"},
    {"model": "llama3.2:3b", "display_name": "Llama 3.2 3B Instruct", "lab": "Meta AI", "params": "3.2B"},
    {"model": "qwen2.5:3b", "display_name": "Qwen 2.5 3B Instruct", "lab": "Alibaba Cloud", "params": "3.1B"},
    {"model": "phi3.5:3.8b", "display_name": "Phi-3.5 Mini 3.8B Instruct", "lab": "Microsoft", "params": "3.8B"},
    {"model": "granite3.3:2b", "display_name": "Granite 3.3 2B Instruct", "lab": "IBM Research", "params": "2.0B"},
]

METHOD_LABELS_NOTES = {
    "tfidf": ("TF-IDF (Sublinear)", "Leksikal / Sparse", "Sangat cepat (~1.5 ms), efektif pada kata identik, lemah pada sinonim/parafrase Indonesia."),
    "bm25": ("BM25 Okapi", "Leksikal / Sparse", "Unggul di kecocokan leksikal standar (IslamQA Asli MRR 0.967), membantu pada Hadis (istilah eksak), terbatas pada parafrase."),
    "bm25plus": ("BM25+", "Leksikal / Sparse", "Menangani dokumen panjang lebih stabil daripada BM25 Okapi (Al-Qur'an MRR 0.120, Parafrase MRR 0.237)."),
    "word2vec": ("Word2Vec (TF-IDF Avg)", "Distributional", "Dilatih khusus pada korpus Indonesia kita, sangat cepat (<1 ms), kalah di keselarasan konteks kalimat penuh."),
    "doc2vec": ("Doc2Vec (PV-DBOW)", "Distributional", "Menangkap topik dokumen pada parafrase cukup baik (MRR 0.236), namun lemah pada ayat pendek Al-Qur'an."),
    "splade": ("Multilingual SPLADE", "Neural Sparse", "Ekspansi subword neural multibahasa (Parafrase 0.223), memberi sinyal pelengkap penting saat digabung di Weighted 3-Way."),
    "e5_small": ("Multilingual-E5-Small", "Dense Bi-Encoder (384d)", "Sangat ringan dan cepat (~10.9 ms) dengan skor Asli 1.000, namun kapasitas 384-dim masih terbatas pada Al-Qur'an."),
    "nomic_v2": ("Nomic-Embed-v2-MoE", "Dense Bi-Encoder (768d MoE)", "Peringkat #1 keseluruhan 12 metode (Composite 0.3543), unggul kuat pada Al-Qur'an (MRR 0.2007) dan Asli (1.000)."),
    "bge_m3": ("BGE-M3", "Dense Bi-Encoder (1024d)", "Tertinggi pada soal parafrase Bahasa Indonesia (MRR 0.5905) dengan latensi cepat GPU (18.5 ms), runner-up Composite 0.3534."),
    "hybrid_rrf": ("Hybrid RRF Setara (BM25 + Nomic-v2)", "Hybrid Fusion", "Meraih MRR Hadis tertinggi ke-1 (0.0732), tetapi bobot setara menarik turun performa Parafrase Dense (0.353 vs 0.501)."),
    "hybrid_weighted_3way": ("Weighted 3-Way Hybrid (0.10 BM25+ + 0.20 SPLADE + 0.70 Nomic-v2)", "Improving Hybrid Fusion", "Hasil improving atas RRF setara: menaikkan Parafrase MRR dari 0.353 -> 0.484 & meraih Recall@10 Macro tertinggi (0.4031)."),
    "rerank": ("Cross-Encoder Rerank (mmarco-MiniLM / Nomic-v2)", "Two-Stage Cross-Encoder", "Kapasitas MiniLM 12-layer kurang mendalami kosakata fikih Indonesia+Arab serta ~5.5x lebih lambat (194 ms)."),
}

REFUSAL_PATTERN_ID = re.compile(
    r"tidak menjawab|belum menjawab|tidak ditemukan|tidak membahas|tidak tersedia|"
    r"tidak secara langsung|tidak cukup|tidak mencantumkan|tidak relevan|"
    r"do not answer|does not answer|not contain|cannot answer",
    re.I,
)


def unload_model(model: str) -> None:
    try:
        ollama.chat(model=model, messages=[], keep_alive=0)
    except Exception:
        pass
    time.sleep(0.8)


def embed_texts_nomic(texts: list[str], batch_size: int = 16) -> np.ndarray:
    vecs = []
    for start in range(0, len(texts), batch_size):
        batch = ["search_document: " + str(t)[:2500] for t in texts[start : start + batch_size]]
        resp = ollama.embed(model=NOMIC_MODEL, input=batch, truncate=True)
        vecs.extend(resp["embeddings"])
    try:
        ollama.embed(model=NOMIC_MODEL, input=["done"], keep_alive=0)
    except Exception:
        pass
    return _l2_normalize(np.asarray(vecs, dtype=np.float32))


def build_paraphrase_contexts(corpora: dict, qrels_q: pd.DataFrame) -> list[dict]:
    print(f"\n=== [1/3] MENYUSUN KONTEKS INDONESIAN IDENTIK (Retriever: {BEST_RETRIEVER_KEY}) ===")
    bot = IslamQAChatbot(BEST_RETRIEVER_KEY, corpora=corpora)
    para = qrels_q[qrels_q["jenis"] == "parafrase"].reset_index(drop=True)
    contexts = []
    for _, row in para.iterrows():
        query = str(row["query"])
        gt_doc_id = str(row["doc_id"])
        q_res = bot.retrieve_questions(query, k=N_CONTEXT)
        d_res = bot.retrieve_dalil(query, k_quran=N_CONTEXT, k_hadith=N_CONTEXT)
        combined = {**q_res, **d_res}
        sources = bot.sources_for_llm(combined, n=N_CONTEXT)
        prompt = build_prompt(query, sources)
        source_ids = [sid for sid, _ in sources]
        context_text = "\n\n".join(text for _, text in sources)
        gt_row = corpora["islamqa"].loc[gt_doc_id]
        gt_answer = shorten(gt_row["jawaban"], 250)
        gt_in_context = gt_doc_id in [str(r["doc_id"]) for r in q_res["islamqa"]]
        contexts.append({
            "query_id": str(row["query_id"]),
            "query": query,
            "gt_doc_id": gt_doc_id,
            "gt_judul": str(gt_row["judul"]),
            "gt_answer": gt_answer,
            "gt_in_context": gt_in_context,
            "prompt": prompt,
            "source_ids": source_ids,
            "context_text": context_text,
        })
    found_cnt = sum(1 for c in contexts if c["gt_in_context"])
    print(f"Total soal uji parafrase: {len(contexts)} | GT IslamQA masuk Top-3 konteks: {found_cnt}/{len(contexts)}")
    return contexts


def run_five_llms(contexts: list[dict]) -> list[dict]:
    print(f"\n=== [2/3] BENCHMARK 5 MODEL LLM BAHASA INDONESIA ({len(contexts)} SOAL) ===")
    installed = {m.model for m in ollama.list().models}
    print("Model terpasang di Ollama:", sorted(installed))

    records = []
    for spec in LLM_SPECS:
        model = spec["model"]
        if model not in installed:
            raise RuntimeError(f"Model {model} belum terpasang di Ollama. Terpasang: {sorted(installed)}")
        print(f"\n-> Memuat & menguji {model} ({spec['lab']}, {spec['params']}) ...")
        ollama.chat(
            model=model,
            messages=[{"role": "user", "content": "Jawab dengan kata: Siap."}],
            options={"num_predict": 6, "num_ctx": 512, "temperature": 0.0},
        )
        t_start = time.perf_counter()
        for idx, ctx in enumerate(contexts, 1):
            t0 = time.perf_counter()
            resp = ollama.chat(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": ctx["prompt"]},
                ],
                options=LLM_OPTIONS,
            )
            lat = time.perf_counter() - t0
            ans = strip_thinking(resp["message"]["content"])
            valid, invalid = check_citations(ans, ctx["source_ids"])
            records.append({
                "model": model,
                "display_name": spec["display_name"],
                "lab": spec["lab"],
                "params": spec["params"],
                "query_id": ctx["query_id"],
                "query": ctx["query"],
                "gt_doc_id": ctx["gt_doc_id"],
                "gt_judul": ctx["gt_judul"],
                "gt_in_context": ctx["gt_in_context"],
                "answer": ans,
                "word_count": len(ans.split()),
                "latency_s": round(lat, 3),
                "valid_citations": ", ".join(valid),
                "invalid_citations": ", ".join(invalid),
                "n_valid": len(valid),
                "n_invalid": len(invalid),
                "ctx_idx": idx - 1,
            })
            if idx % 10 == 0 or idx == len(contexts):
                print(
                    f"   [{idx:02d}/{len(contexts)}] {ctx['query_id']} | {lat:5.2f}s | "
                    f"valid={len(valid)} invalid={len(invalid)} | {len(ans.split())} kata"
                )
        print(f"   Selesai {model} dalam {time.perf_counter() - t_start:.1f}s")
        unload_model(model)
    return records


def describe_llm(row: pd.Series, rank: int, best_row: pd.Series) -> str:
    cit_pct = row["citation_precision"] * 100
    hal = row["hallucinated_citations"]
    lat = row["latency_s"]
    if rank == 1:
        return (
            f"Peringkat #1 dengan Composite Score tertinggi ({row['composite_score']:.3f}): "
            f"presisi sitasi {cit_pct:.1f}% (halusinasi rata-rata {hal:.2f}/soal), "
            f"keselarasan jawaban {row['answer_similarity']:.3f}, dan latensi {lat:.1f} dtk/soal."
        )
    diff = best_row["composite_score"] - row["composite_score"]
    return (
        f"Selisih -{diff:.3f} di bawah pemenang. Presisi sitasi {cit_pct:.1f}% "
        f"(halusinasi {hal:.2f}/soal), faithfulness {row['context_faithfulness']:.3f}, "
        f"latensi rata-rata {lat:.1f} dtk/soal."
    )


def plot_llm_benchmark(summary_df: pd.DataFrame, out_path: Path, n_q: int) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#cbd5e1"})
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.5, 1.0]})

    models = summary_df["model"].tolist()
    x = np.arange(len(models))
    w = 0.19
    metrics_cfg = [
        ("composite_score", "Composite Score", "#0f766e"),
        ("citation_precision", "Presisi Sitasi", "#ca8a04"),
        ("answer_similarity", "Keselarasan Jawaban", "#0284c7"),
        ("context_faithfulness", "Context Faithfulness", "#64748b"),
    ]
    ax1 = axes[0]
    for idx, (col, label, color) in enumerate(metrics_cfg):
        offset = (idx - 1.5) * w
        bars = ax1.bar(x + offset, summary_df[col], width=w, label=label, color=color, edgecolor="white", linewidth=0.5)
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=14, ha="right", fontsize=9)
    ax1.set_ylim(0, 1.15)
    ax1.set_title(f"Perbandingan 5 Model LLM Lokal pada {n_q} Soal Parafrase Indonesia", fontweight="bold", pad=10)
    ax1.grid(axis="y", alpha=0.25)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(loc="upper right", fontsize=8, frameon=False)

    ax2 = axes[1]
    y = np.arange(len(models))
    colors = ["#0f766e" if i == 0 else "#64748b" for i in range(len(models))]
    bars2 = ax2.barh(y, summary_df["composite_score"], color=colors, height=0.55)
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"{r['display_name']}\n({r['lab']})" for _, r in summary_df.iterrows()], fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.08)
    ax2.set_title("Peringkat Composite Score & Rata-rata Latensi", fontweight="bold", pad=10)
    ax2.grid(axis="x", alpha=0.25)
    ax2.spines[["top", "right"]].set_visible(False)
    for idx_b, (b, (_, row)) in enumerate(zip(bars2, summary_df.iterrows())):
        w_val = b.get_width()
        ax2.text(
            w_val + 0.015,
            b.get_y() + b.get_height() / 2,
            f"{w_val:.3f} ({row['latency_s']:.1f}s)",
            va="center",
            fontsize=8.5,
            fontweight="bold" if idx_b == 0 else "normal",
        )

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_selected_models_json(summary_df: pd.DataFrame) -> dict:
    ret_df = pd.read_csv(OUTPUTS_DIR / "eval_retrieval_metode.csv")
    ab_df = pd.read_csv(OUTPUTS_DIR / "eval_improving_ablation.csv")
    data_stats = json.loads((OUTPUTS_DIR / "data_collection_stats.json").read_text(encoding="utf-8"))

    retrieval_benchmarks = []
    for _, r in ret_df.iterrows():
        m = str(r["method"])
        lbl, cat, note = METHOD_LABELS_NOTES.get(m, (str(r["label"]), str(r["kategori"]), ""))
        retrieval_benchmarks.append({
            "method": m,
            "label": lbl,
            "kategori": cat,
            "islamqa_asli_mrr10": round(float(r["islamqa_asli_mrr10"]), 4),
            "islamqa_para_mrr10": round(float(r["islamqa_para_mrr10"]), 4),
            "islamqa_all_mrr10": round(float(r["islamqa_all_mrr10"]), 4),
            "quran_mrr10": round(float(r["quran_mrr10"]), 4),
            "hadith_mrr10": round(float(r["hadith_mrr10"]), 4),
            "macro_mrr10": round(float(r["macro_mrr10"]), 4),
            "macro_ndcg10": round(float(r["macro_ndcg10"]), 4),
            "macro_r10": round(float(r["macro_r10"]), 4),
            "macro_composite": round(float(r["macro_composite"]), 4),
            "avg_latency_ms": round(float(r["avg_latency_ms"]), 1),
            "is_best": m == BEST_RETRIEVER_KEY,
            "notes": note,
        })

    improving_ablation = []
    for _, r in ab_df.iterrows():
        improving_ablation.append({
            "config": str(r["config"]),
            "macro_mrr10": round(float(r["macro_mrr10"]), 4),
            "macro_ndcg10": round(float(r["macro_ndcg10"]), 4),
            "macro_recall10": round(float(r["macro_recall10"]), 4),
            "macro_composite": round(float(r["macro_composite"]), 4),
        })

    best_llm_row = summary_df.iloc[0]
    llm_benchmarks = []
    for idx, row in summary_df.iterrows():
        rank = idx + 1
        llm_benchmarks.append({
            "rank": rank,
            "model": row["model"],
            "display_name": row["display_name"],
            "lab": row["lab"],
            "params": row["params"],
            "composite_score": round(float(row["composite_score"]), 4),
            "citation_precision": round(float(row["citation_precision"]), 4),
            "citation_rate": round(float(row["citation_rate"]), 4),
            "hallucinated_citations": round(float(row["hallucinated_citations"]), 3),
            "context_faithfulness": round(float(row["context_faithfulness"]), 4),
            "answer_similarity": round(float(row["answer_similarity"]), 4),
            "rouge_l_f1": round(float(row["rouge_l_f1"]), 4),
            "latency_s": round(float(row["latency_s"]), 2),
            "word_count": round(float(row["word_count"]), 1),
            "is_best": idx == 0,
            "notes": describe_llm(row, rank, best_llm_row),
        })

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "best_retriever": BEST_RETRIEVER_KEY,
        "best_retriever_label": "Nomic-Embed-v2-MoE (768-dim Dense)",
        "best_retriever_reason": (
            "Peringkat #1 dari 12 metode retrieval pada 3 dataset Bahasa Indonesia (Macro Composite 0.3543, "
            "MRR@10 Asli 1.000, MRR@10 Al-Qur'an tertinggi 0.2007, dan latensi ringan 35.3 ms/query)."
        ),
        "best_llm": str(best_llm_row["model"]),
        "best_llm_label": str(best_llm_row["display_name"]),
        "best_llm_lab": str(best_llm_row["lab"]),
        "best_llm_reason": (
            f"Meraih Composite Score tertinggi ({best_llm_row['composite_score']:.4f}) dari 5 LLM pada "
            f"30 soal parafrase Bahasa Indonesia, dengan presisi sitasi {best_llm_row['citation_precision']*100:.1f}%, "
            f"keselarasan jawaban {best_llm_row['answer_similarity']:.3f}, dan latensi {best_llm_row['latency_s']:.1f} dtk/soal."
        ),
        "corpus_stats": {
            "total": int(data_stats["summary"]["total_clean_documents"]),
            "islamqa": int(data_stats["summary"]["islamqa_clean"]),
            "quran": int(data_stats["summary"]["quran_clean"]),
            "hadith": int(data_stats["summary"]["hadith_clean"]),
            "categories": 11,
            "hadith_books": 5,
            "category_distribution": data_stats["islamqa"]["category_distribution"],
            "book_breakdown": data_stats["hadith"]["book_breakdown"],
        },
        "retrieval_benchmarks": retrieval_benchmarks,
        "improving_ablation": improving_ablation,
        "llm_benchmarks": llm_benchmarks,
    }


def compute_metrics_and_save(contexts: list[dict], records: list[dict]) -> pd.DataFrame:
    print("\n=== [3/3] MENGHITUNG METRIK OBJEKTIF & MEMILIH LLM TERBAIK ===")
    ctx_texts = [c["context_text"] for c in contexts]
    gt_texts = [c["gt_answer"] for c in contexts]
    ans_texts = [r["answer"] if r["answer"].strip() else "(kosong)" for r in records]

    print("Menghitung vektor embedding nomic-embed-text-v2-moe untuk faithfulness & keselarasan jawaban...")
    ctx_vecs = embed_texts_nomic(ctx_texts)
    gt_vecs = embed_texts_nomic(gt_texts)
    ans_vecs = embed_texts_nomic(ans_texts)

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)

    for i, rec in enumerate(records):
        ci = rec.pop("ctx_idx")
        gt_ans = contexts[ci]["gt_answer"]
        answer = rec["answer"]
        n_valid = rec["n_valid"]
        n_invalid = rec["n_invalid"]
        if n_valid + n_invalid > 0:
            cit_prec = n_valid / (n_valid + n_invalid)
        else:
            cit_prec = 1.0 if REFUSAL_PATTERN_ID.search(answer) else 0.0
        cit_rate = 1.0 if n_valid >= 1 else 0.0
        ctx_faith = float(np.clip(np.dot(ans_vecs[i], ctx_vecs[ci]), 0.0, 1.0))
        ans_sim = float(np.clip(np.dot(ans_vecs[i], gt_vecs[ci]), 0.0, 1.0))
        rouge_l = float(scorer.score(gt_ans, answer)["rougeL"].fmeasure) if answer.strip() else 0.0
        composite = 0.30 * cit_prec + 0.25 * ans_sim + 0.20 * ctx_faith + 0.15 * rouge_l + 0.10 * cit_rate
        rec["citation_precision"] = round(cit_prec, 4)
        rec["citation_rate"] = round(cit_rate, 4)
        rec["hallucinated_citations"] = n_invalid
        rec["context_faithfulness"] = round(ctx_faith, 4)
        rec["answer_similarity"] = round(ans_sim, 4)
        rec["rouge_l_f1"] = round(rouge_l, 4)
        rec["composite_score"] = round(composite, 4)

    detail_df = pd.DataFrame(records)
    detail_df.to_csv(OUTPUTS_DIR / "eval_llm_detail.csv", index=False, encoding="utf-8")

    agg_cols = [
        "composite_score", "citation_precision", "citation_rate", "hallucinated_citations",
        "context_faithfulness", "answer_similarity", "rouge_l_f1", "latency_s", "word_count",
    ]
    summary_df = (
        detail_df.groupby(["model", "display_name", "lab", "params"], sort=False)[agg_cols]
        .mean()
        .reset_index()
        .sort_values(
            by=["composite_score", "citation_precision", "answer_similarity", "latency_s"],
            ascending=[False, False, False, True],
        )
        .reset_index(drop=True)
    )
    summary_df.round(4).to_csv(OUTPUTS_DIR / "eval_llm_metode.csv", index=False, encoding="utf-8")
    assert not summary_df.isna().any().any() and not detail_df.isna().any().any()

    print("\nRingkasan Benchmark 5 Model LLM (Bahasa Indonesia):")
    print(summary_df.round(4).to_string(index=False))

    plot_llm_benchmark(summary_df, OUTPUTS_DIR / "eval_llm_metode.png", len(contexts))
    selected = build_selected_models_json(summary_df)
    (OUTPUTS_DIR / "selected_models.json").write_text(
        json.dumps(selected, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nPemenang LLM: {selected['best_llm']} ({selected['best_llm_label']})")
    return summary_df


def main() -> None:
    corpora = load_corpora()
    qrels_q = pd.read_csv(DATA_DIR / "qrels_question.csv", dtype=str)
    contexts = build_paraphrase_contexts(corpora, qrels_q)
    records = run_five_llms(contexts)
    compute_metrics_and_save(contexts, records)


if __name__ == "__main__":
    main()
