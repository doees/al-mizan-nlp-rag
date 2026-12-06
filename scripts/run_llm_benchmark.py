"""Evaluasi komparatif 5 metode retrieval & 5 model LLM generator pada korpus AL-MIZAN.

Menjalankan:
1. Verifikasi 5 metode retrieval (`tfidf`, `bm25`, `dense`, `hybrid`, `rerank`)
   pada 50 soal uji (`data/qrels_question.csv`) dan membaca metrik lengkap
   dari `outputs/eval_retrieval_metode.csv` (48.711 dokumen).
2. Benchmark 5 model LLM open-weight dari 5 laboratorium berbeda pada 25 soal
   parafrase (`Q26`-`Q50`) dengan konteks identik dari retriever terbaik (`dense`).
3. Menghitung metrik objektif (`citation_precision`, `citation_rate`,
   `hallucinated_citations`, `context_faithfulness`, `answer_similarity`,
   `rouge_l_f1`, `latency_s`, `composite_score`) dan menyimpan:
   - `outputs/eval_llm_detail.csv`
   - `outputs/eval_llm_metode.csv`
   - `outputs/eval_llm_metode.png`
   - `outputs/selected_models.json`
"""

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

from islamqa_rag.config import DATA_DIR, LLM_OPTIONS, N_CONTEXT, OUTPUTS_DIR
from islamqa_rag.data import load_corpora
from islamqa_rag.generator import SYSTEM_PROMPT, build_prompt, check_citations
from islamqa_rag.pipeline import METHODS, IslamQAChatbot, build_retriever, shorten
from islamqa_rag.retrievers import embed

LLM_SPECS = [
    {
        "model": "llama3.2:3b",
        "display_name": "Llama 3.2 3B Instruct",
        "lab": "Meta AI",
        "params": "3.2B",
    },
    {
        "model": "qwen2.5:3b",
        "display_name": "Qwen 2.5 3B Instruct",
        "lab": "Alibaba Cloud",
        "params": "3.1B",
    },
    {
        "model": "gemma3:4b",
        "display_name": "Gemma 3 4B Instruct",
        "lab": "Google DeepMind",
        "params": "4.0B",
    },
    {
        "model": "phi3.5:3.8b",
        "display_name": "Phi-3.5 Mini 3.8B Instruct",
        "lab": "Microsoft",
        "params": "3.8B",
    },
    {
        "model": "granite3.3:2b",
        "display_name": "Granite 3.3 2B Instruct",
        "lab": "IBM Research",
        "params": "2.0B",
    },
]

RETRIEVER_META = {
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

REFUSAL_PATTERN = re.compile(
    r"do not answer|does not answer|not contain|no relevant|cannot answer|"
    r"insufficient|not mentioned|not provide|do not address|do not directly",
    re.I,
)


def strip_thinking(text: str) -> str:
    """Hilangkan blok <think>...</think> bila model mengeluarkannya."""
    cleaned = re.sub(r"<think>.*?</think>", "", str(text), flags=re.S).strip()
    return cleaned


def verify_five_retrievers(corpora: dict, qrels_q: pd.DataFrame) -> pd.DataFrame:
    """Verifikasi lokal bahwa ke-5 retriever berjalan bebas error pada 50 soal uji."""
    print("\n=== [1/4] VERIFIKASI 5 METODE RETRIEVAL (50 SOAL UJI) ===")
    islamqa_df = corpora["islamqa"]
    rows = []
    for method in METHODS:
        t0 = time.perf_counter()
        ret = build_retriever(method, "islamqa", islamqa_df)
        build_s = time.perf_counter() - t0
        for jenis in ["asli", "parafrase"]:
            sub = qrels_q[qrels_q["jenis"] == jenis]
            hits5, mrrs = [], []
            q_t0 = time.perf_counter()
            for _, r in sub.iterrows():
                ranked = [d for d, _ in ret.search(r["query"], 10)]
                target = r["doc_id"]
                hits5.append(1.0 if target in ranked[:5] else 0.0)
                pos = ranked.index(target) + 1 if target in ranked else None
                mrrs.append(1.0 / pos if pos else 0.0)
            elapsed_ms = (time.perf_counter() - q_t0) * 1000 / len(sub)
            rows.append({
                "tugas": f"pertanyaan ({jenis})",
                "metode": method,
                "Hit@5_local": round(float(np.mean(hits5)), 4),
                "MRR_local": round(float(np.mean(mrrs)), 4),
                "build_s": round(build_s, 2),
                "ms_per_query": round(elapsed_ms, 1),
            })
    ver_df = pd.DataFrame(rows)
    print(ver_df.to_string(index=False))

    bot_dense = IslamQAChatbot("dense", corpora=corpora)
    sample_dalil = bot_dense.retrieve_dalil("what does envy mean in islam?", k_quran=3, k_hadith=3)
    assert len(sample_dalil["quran"]) == 3 and len(sample_dalil["hadith"]) == 3
    print("Verifikasi Dense multi-korpus (islamqa + quran + hadith): OK")
    return ver_df


def build_paraphrase_contexts(corpora: dict, qrels_q: pd.DataFrame) -> list[dict]:
    """Ambil top-3 sumber per korpus memakai retriever terbaik (`dense`) untuk Q26-Q50."""
    print("\n=== [2/4] MENYUSUN KONTEKS IDENTIK (RETRIEVER TERBAIK: DENSE) ===")
    bot = IslamQAChatbot("dense", corpora=corpora)
    para = qrels_q[qrels_q["jenis"] == "parafrase"].reset_index(drop=True)
    contexts = []
    for _, row in para.iterrows():
        query = row["query"]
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
        gt_in_context = gt_doc_id in [r["doc_id"] for r in q_res["islamqa"]]
        contexts.append({
            "query_id": row["query_id"],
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
    print(f"Total soal uji parafrase: {len(contexts)} | GT IslamQA masuk Top-3 konteks Dense: {found_cnt}/{len(contexts)}")
    return contexts


def unload_model(model: str) -> None:
    """Kosongkan VRAM GPU sebelum berganti model LLM."""
    try:
        ollama.chat(model=model, messages=[], keep_alive=0)
    except Exception:
        pass
    time.sleep(0.8)


def run_five_llms(contexts: list[dict]) -> list[dict]:
    """Jalankan ke-5 model LLM secara sekuensial di GPU pada 25 konteks identik."""
    print("\n=== [3/4] BENCHMARK 5 MODEL LLM SECARA SEKUENSIAL DI GPU ===")
    installed = {m.model for m in ollama.list().models}
    print("Model terpasang di Ollama:", sorted(installed))

    records = []
    for spec in LLM_SPECS:
        model = spec["model"]
        if model not in installed:
            raise RuntimeError(f"Model {model} belum terpasang di Ollama. Terpasang: {sorted(installed)}")
        print(f"\n-> Memuat & menguji {model} ({spec['lab']}, {spec['params']}) ...")
        # Warm-up singkat agar waktu load dari disk tidak masuk ke latensi per soal
        ollama.chat(
            model=model,
            messages=[{"role": "user", "content": "Reply with OK."}],
            options={"num_predict": 5, "num_ctx": 512, "temperature": 0.0},
        )
        t_model_start = time.perf_counter()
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
            latency_s = time.perf_counter() - t0
            answer = strip_thinking(resp["message"]["content"])
            valid, invalid = check_citations(answer, ctx["source_ids"])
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
                "answer": answer,
                "word_count": len(answer.split()),
                "latency_s": round(latency_s, 3),
                "valid_citations": ", ".join(valid),
                "invalid_citations": ", ".join(invalid),
                "n_valid": len(valid),
                "n_invalid": len(invalid),
                "ctx_idx": idx - 1,
            })
            print(f"   [{idx:02d}/25] {ctx['query_id']} | {latency_s:5.2f}s | valid={len(valid)} invalid={len(invalid)} | {len(answer.split())} kata")
        print(f"   Selesai {model} dalam {time.perf_counter() - t_model_start:.1f}s")
        unload_model(model)
    return records


def compute_metrics_and_save(contexts: list[dict], records: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Hitung metrik semantik, sitasi, ROUGE-L, Composite Score, grafik, dan selected_models.json."""
    print("\n=== [4/4] MENGHITUNG METRIK OBJEKTIF & MEMILIH MODEL TERBAIK ===")
    ctx_texts = [c["context_text"] for c in contexts]
    gt_texts = [c["gt_answer"] for c in contexts]
    ans_texts = [r["answer"] if r["answer"].strip() else "(empty)" for r in records]

    print("Menghitung vektor embedding nomic-embed-text-v2-moe untuk evaluasi semantik...")
    ctx_vecs = embed(ctx_texts, "search_document: ", batch_size=16)
    gt_vecs = embed(gt_texts, "search_document: ", batch_size=16)
    ans_vecs = embed(ans_texts, "search_document: ", batch_size=16)
    unload_model("nomic-embed-text-v2-moe")

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    for i, rec in enumerate(records):
        ci = rec.pop("ctx_idx")
        gt_ans = contexts[ci]["gt_answer"]
        answer = rec["answer"]

        n_valid = rec["n_valid"]
        n_invalid = rec["n_invalid"]
        if n_valid + n_invalid > 0:
            cit_prec = n_valid / (n_valid + n_invalid)
        else:
            cit_prec = 1.0 if REFUSAL_PATTERN.search(answer) else 0.0

        cit_rate = 1.0 if n_valid >= 1 else 0.0
        ctx_faith = float(np.clip(np.dot(ans_vecs[i], ctx_vecs[ci]), 0.0, 1.0))
        ans_sim = float(np.clip(np.dot(ans_vecs[i], gt_vecs[ci]), 0.0, 1.0))
        rouge_l = float(scorer.score(gt_ans, answer)["rougeL"].fmeasure) if answer.strip() else 0.0
        composite = (
            0.30 * cit_prec
            + 0.25 * ans_sim
            + 0.20 * ctx_faith
            + 0.15 * rouge_l
            + 0.10 * cit_rate
        )
        rec["citation_precision"] = round(cit_prec, 4)
        rec["citation_rate"] = round(cit_rate, 4)
        rec["hallucinated_citations"] = n_invalid
        rec["context_faithfulness"] = round(ctx_faith, 4)
        rec["answer_similarity"] = round(ans_sim, 4)
        rec["rouge_l_f1"] = round(rouge_l, 4)
        rec["composite_score"] = round(composite, 4)

    detail_df = pd.DataFrame(records)
    detail_path = OUTPUTS_DIR / "eval_llm_detail.csv"
    detail_df.to_csv(detail_path, index=False)

    agg_cols = [
        "composite_score",
        "citation_precision",
        "citation_rate",
        "hallucinated_citations",
        "context_faithfulness",
        "answer_similarity",
        "rouge_l_f1",
        "latency_s",
        "word_count",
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
    summary_path = OUTPUTS_DIR / "eval_llm_metode.csv"
    summary_df.round(4).to_csv(summary_path, index=False)
    print("\nRingkasan Benchmark 5 Model LLM:")
    print(summary_df.round(4).to_string(index=False))

    plot_llm_benchmark(summary_df, OUTPUTS_DIR / "eval_llm_metode.png")
    selected = build_selected_models_json(summary_df)
    selected_path = OUTPUTS_DIR / "selected_models.json"
    selected_path.write_text(json.dumps(selected, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nTersimpan:\n- {detail_path}\n- {summary_path}\n- {OUTPUTS_DIR / 'eval_llm_metode.png'}\n- {selected_path}")
    return detail_df, summary_df, selected


def plot_llm_benchmark(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Buat grafik komparatif 5 model LLM."""
    plt.rcParams["axes.edgecolor"] = "#333333"
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.5, 1.0]})

    models = summary_df["model"].tolist()
    x = np.arange(len(models))
    w = 0.19
    metrics_cfg = [
        ("composite_score", "Composite Score", "#C8A96E"),
        ("citation_precision", "Citation Precision", "#4F8A8B"),
        ("answer_similarity", "Answer Similarity", "#7C9D96"),
        ("context_faithfulness", "Context Faithfulness", "#94A3B8"),
    ]
    ax1 = axes[0]
    for idx, (col, label, color) in enumerate(metrics_cfg):
        offset = (idx - 1.5) * w
        bars = ax1.bar(x + offset, summary_df[col], width=w, label=label, color=color, edgecolor="white", linewidth=0.5)
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=15, ha="right", fontsize=9)
    ax1.set_ylim(0, 1.12)
    ax1.set_title("Perbandingan Skor Kualitas 5 Model LLM (25 Soal Parafrase)", fontsize=11, fontweight="bold", pad=10)
    ax1.grid(axis="y", alpha=0.25)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(loc="upper right", fontsize=8, frameon=False)

    ax2 = axes[1]
    y = np.arange(len(models))
    colors = ["#C8A96E" if i == 0 else "#64748B" for i in range(len(models))]
    bars2 = ax2.barh(y, summary_df["composite_score"], color=colors, height=0.55)
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"{r['display_name']}\n({r['lab']})" for _, r in summary_df.iterrows()], fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.05)
    ax2.set_title("Peringkat Composite Score & Rata-rata Latensi", fontsize=11, fontweight="bold", pad=10)
    ax2.grid(axis="x", alpha=0.25)
    ax2.spines[["top", "right"]].set_visible(False)
    for b, (_, row) in zip(bars2, summary_df.iterrows()):
        w_val = b.get_width()
        ax2.text(
            w_val + 0.015,
            b.get_y() + b.get_height() / 2,
            f"{w_val:.3f}  ({row['latency_s']:.1f}s/soal)",
            va="center",
            fontsize=8.5,
            fontweight="bold" if row.name == 0 else "normal",
        )

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def describe_llm(row: pd.Series, rank: int, best_row: pd.Series) -> str:
    """Buat deskripsi ringkas faktual berbahasa Indonesia berdasarkan metrik riil."""
    cit_pct = row["citation_precision"] * 100
    hal = row["hallucinated_citations"]
    lat = row["latency_s"]
    if rank == 1:
        return (
            f"Peringkat #1 dengan Composite Score tertinggi ({row['composite_score']:.3f}): "
            f"validitas sitasi {cit_pct:.1f}% (halusinasi rata-rata {hal:.2f}/soal), "
            f"keselarasan jawaban {row['answer_similarity']:.3f}, dan latensi {lat:.1f} dtk/soal."
        )
    diff = best_row["composite_score"] - row["composite_score"]
    return (
        f"Selisih -{diff:.3f} di bawah pemenang. Validitas sitasi {cit_pct:.1f}% "
        f"(halusinasi {hal:.2f}/soal), faithfulness {row['context_faithfulness']:.3f}, "
        f"latensi rata-rata {lat:.1f} dtk/soal."
    )


def build_selected_models_json(summary_df: pd.DataFrame) -> dict:
    """Gabungkan hasil benchmark 5 retriever (dari eval_retrieval_metode.csv) & 5 LLM."""
    ret_df = pd.read_csv(OUTPUTS_DIR / "eval_retrieval_metode.csv")
    ret_lookup = {(r["tugas"], r["metode"]): r for _, r in ret_df.iterrows()}

    retrieval_benchmarks = []
    for method in ["dense", "rerank", "hybrid", "bm25", "tfidf"]:
        asli = ret_lookup[("pertanyaan (asli)", method)]
        para = ret_lookup[("pertanyaan (parafrase)", method)]
        ayat = ret_lookup[("ayat", method)]
        had_all = ret_lookup[("hadis (semua)", method)]
        had_ver = ret_lookup[("hadis (terverifikasi)", method)]
        p5, r5 = float(para["P@5"]), float(para["R@5"])
        f1_5 = round((2 * p5 * r5 / (p5 + r5)) if (p5 + r5) else 0.0, 3)
        meta = RETRIEVER_META[method]
        retrieval_benchmarks.append({
            "method": method,
            "label": meta["label"],
            "type": meta["type"],
            "mrr_asli": round(float(asli["MRR"]), 4),
            "mrr_parafrase": round(float(para["MRR"]), 4),
            "hit5_parafrase": round(float(para["Hit@5"]), 4),
            "f1_parafrase": f1_5,
            "mrr_ayat": round(float(ayat["MRR"]), 4),
            "mrr_hadith_all": round(float(had_all["MRR"]), 4),
            "mrr_hadith_verified": round(float(had_ver["MRR"]), 4),
            "ms_total_parafrase": round(float(para["ms_total"]), 1),
            "is_best": method == "dense",
            "notes": meta["notes"],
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
        "best_retriever": "dense",
        "best_retriever_label": "Dense (nomic-embed-text-v2-moe)",
        "best_retriever_reason": (
            "Unggul di soal asli (MRR 1.000), soal parafrase (MRR 0.525, F1@5 0.213 — hampir 2x BM25), "
            "dan pencarian ayat Al-Qur'an (MRR 0.141), serta ~17x lebih cepat dari Rerank (94.7 ms vs 1616.7 ms)."
        ),
        "best_llm": str(best_llm_row["model"]),
        "best_llm_label": str(best_llm_row["display_name"]),
        "best_llm_lab": str(best_llm_row["lab"]),
        "best_llm_reason": (
            f"Meraih Composite Score tertinggi ({best_llm_row['composite_score']:.3f}) dari 5 LLM pada 25 soal uji parafrase, "
            f"dengan validitas sitasi {best_llm_row['citation_precision']*100:.1f}%, "
            f"keselarasan jawaban {best_llm_row['answer_similarity']:.3f}, dan rata-rata latensi {best_llm_row['latency_s']:.1f} detik/soal."
        ),
        "corpus_stats": {
            "total": 48711,
            "islamqa": 15750,
            "quran": 6236,
            "hadith": 26725,
            "categories": 11,
            "hadith_books": 5,
        },
        "retrieval_benchmarks": retrieval_benchmarks,
        "llm_benchmarks": llm_benchmarks,
    }


def main():
    corpora = load_corpora()
    qrels_q = pd.read_csv(DATA_DIR / "qrels_question.csv", dtype=str)
    verify_five_retrievers(corpora, qrels_q)
    contexts = build_paraphrase_contexts(corpora, qrels_q)
    records = run_five_llms(contexts)
    compute_metrics_and_save(contexts, records)


if __name__ == "__main__":
    main()
