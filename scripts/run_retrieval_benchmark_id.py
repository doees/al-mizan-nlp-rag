"""Benchmark 12 Metode Retrieval Bahasa Indonesia pada 3 Dataset:
1. IslamQA ID (30 Asli + 30 Parafrase = 60 soal uji)
2. Al-Qur'an ID (300 query terstratifikasi dari qrels_quran.csv)
3. Hadis ID (300 query terstratifikasi terverifikasi dari qrels_hadith.csv)

Menghasilkan:
- outputs/eval_retrieval_metode.csv
- outputs/eval_retrieval_per_dataset.csv
- outputs/eval_improving_ablation.csv
- outputs/eval_retrieval_examples.json
- outputs/eda_corpus_distribution.png
- outputs/eval_retrieval_12metode.png
- outputs/eval_retrieval_per_dataset.png
- outputs/eval_improving_comparison.png
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from islamqa_rag.config import DATA_DIR, HF_CACHE, NOMIC_MODEL, OUTPUTS_DIR
from islamqa_rag.data import load_corpora
from islamqa_rag.pipeline import build_retriever
from islamqa_rag.retrievers import RerankRetriever, WeightedHybridRetriever, release_gpu_models

os.environ.setdefault("HF_HOME", str(HF_CACHE))

METHOD_INFO = {
    "tfidf": ("TF-IDF (Sublinear)", "1. Leksikal / Sparse"),
    "bm25": ("BM25 Okapi", "1. Leksikal / Sparse"),
    "bm25plus": ("BM25+", "1. Leksikal / Sparse"),
    "word2vec": ("Word2Vec (TF-IDF Avg)", "2. Distributional & Neural Sparse"),
    "doc2vec": ("Doc2Vec (PV-DBOW)", "2. Distributional & Neural Sparse"),
    "splade": ("Multilingual SPLADE", "2. Distributional & Neural Sparse"),
    "e5_small": ("Multilingual-E5-Small", "3. Dense Bi-Encoder"),
    "nomic_v2": ("Nomic-Embed-v2-MoE", "3. Dense Bi-Encoder"),
    "bge_m3": ("BGE-M3", "3. Dense Bi-Encoder"),
    "hybrid_rrf": ("Hybrid RRF (BM25 + Best Dense)", "4. Hybrid Fusion & Reranking"),
    "hybrid_weighted_3way": ("Weighted 3-Way Hybrid", "4. Hybrid Fusion & Reranking"),
    "rerank": ("Cross-Encoder Rerank", "4. Hybrid Fusion & Reranking"),
}


# ---------------------------------------------------------------- Metrik IR @K
def eval_metrics_single(ranked_ids: list[str], relevant: set[str]) -> dict:
    hits_10 = [1 if d in relevant else 0 for d in ranked_ids[:10]]
    hits_5 = hits_10[:5]
    n_rel = len(relevant)

    recall_5 = sum(hits_5) / n_rel if n_rel else 0.0
    recall_10 = sum(hits_10) / n_rel if n_rel else 0.0

    # MRR@10
    mrr_10 = 0.0
    for idx, h in enumerate(hits_10, start=1):
        if h:
            mrr_10 = 1.0 / idx
            break

    # nDCG@10 (binary relevance)
    dcg = sum(h / math.log2(idx + 1) for idx, h in enumerate(hits_10, start=1))
    ideal_hits = min(10, n_rel)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    ndcg_10 = dcg / idcg if idcg > 0 else 0.0

    # MAP@10
    if n_rel == 0:
        map_10 = 0.0
    else:
        rel_so_far = 0
        prec_sum = 0.0
        for idx, h in enumerate(hits_10, start=1):
            if h:
                rel_so_far += 1
                prec_sum += rel_so_far / idx
        map_10 = prec_sum / min(10, n_rel)

    return {
        "recall_5": recall_5,
        "recall_10": recall_10,
        "mrr_10": mrr_10,
        "ndcg_10": ndcg_10,
        "map_10": map_10,
    }


def evaluate_query_set(retriever, queries: list[dict], k: int = 10, extra_latency_ms: float = 0.0) -> tuple[dict, list[dict]]:
    per_query = []
    for q in queries:
        t0 = time.perf_counter()
        res = retriever.search(q["query_text"], k=k)
        lat_ms = (time.perf_counter() - t0) * 1000.0 + extra_latency_ms
        ranked_ids = [doc_id for doc_id, _ in res]
        ranked_scores = [round(float(sc), 4) for _, sc in res]
        rel = set(q["relevant_ids"])
        m = eval_metrics_single(ranked_ids, rel)
        m["latency_ms"] = lat_ms
        m["query_id"] = q["query_id"]
        m["top5_ids"] = ranked_ids[:5]
        m["top5_scores"] = ranked_scores[:5]
        hit_rank = next((i + 1 for i, d in enumerate(ranked_ids[:10]) if d in rel), None)
        m["hit_rank"] = hit_rank
        per_query.append(m)

    agg = {
        "recall_5": float(np.mean([r["recall_5"] for r in per_query])),
        "recall_10": float(np.mean([r["recall_10"] for r in per_query])),
        "mrr_10": float(np.mean([r["mrr_10"] for r in per_query])),
        "ndcg_10": float(np.mean([r["ndcg_10"] for r in per_query])),
        "map_10": float(np.mean([r["map_10"] for r in per_query])),
        "latency_ms": float(np.mean([r["latency_ms"] for r in per_query])),
    }
    return agg, per_query


def sample_stratified_queries(
    qrel_df: pd.DataFrame, islamqa_df: pd.DataFrame, max_n: int = 300, seed: int = 42
) -> list[dict]:
    grouped = qrel_df.groupby("query_id")["doc_id"].apply(list).to_dict()
    valid_qids = [qid for qid in grouped if qid in islamqa_df.index]
    sub = islamqa_df.loc[valid_qids].copy()

    if len(sub) > max_n:
        # Stratified proportional sample across kategori
        rng = np.random.default_rng(seed)
        sampled_ids = []
        cats = sub["kategori"].value_counts()
        for cat, cnt in cats.items():
            take = max(1, round(max_n * cnt / len(sub)))
            pool = sub[sub["kategori"] == cat].index.tolist()
            take = min(take, len(pool))
            chosen = rng.choice(pool, size=take, replace=False).tolist()
            sampled_ids.extend(chosen)
        # Adjust exact count to max_n
        if len(sampled_ids) > max_n:
            sampled_ids = rng.choice(sampled_ids, size=max_n, replace=False).tolist()
        elif len(sampled_ids) < max_n:
            remaining = [x for x in valid_qids if x not in set(sampled_ids)]
            need = min(max_n - len(sampled_ids), len(remaining))
            if need > 0:
                sampled_ids.extend(rng.choice(remaining, size=need, replace=False).tolist())
        valid_qids = list(sampled_ids)

    queries = []
    for qid in sorted(valid_qids, key=lambda x: int(x) if str(x).isdigit() else 0):
        row = islamqa_df.loc[qid]
        queries.append({
            "query_id": str(qid),
            "query_text": str(row["judul"]),
            "jenis": str(row["kategori"]),
            "relevant_ids": [str(x) for x in grouped[qid]],
        })
    return queries


def build_query_sets(corpora: dict) -> dict[str, list[dict]]:
    islamqa_df = corpora["islamqa"]
    qq = pd.read_csv(DATA_DIR / "qrels_question.csv", dtype=str)
    asli_q = [
        {
            "query_id": r["query_id"],
            "query_text": r["query"],
            "jenis": "asli",
            "relevant_ids": [r["doc_id"]],
        }
        for _, r in qq[qq["jenis"] == "asli"].iterrows()
    ]
    para_q = [
        {
            "query_id": r["query_id"],
            "query_text": r["query"],
            "jenis": "parafrase",
            "relevant_ids": [r["doc_id"]],
        }
        for _, r in qq[qq["jenis"] == "parafrase"].iterrows()
    ]
    all_iq = asli_q + para_q

    qrels_q = pd.read_csv(DATA_DIR / "qrels_quran.csv", dtype=str)
    quran_q = sample_stratified_queries(qrels_q, islamqa_df, max_n=300, seed=42)

    qrels_h = pd.read_csv(DATA_DIR / "qrels_hadith.csv", dtype={"query_id": str, "doc_id": str})
    qrels_h_ver = qrels_h[qrels_h["terverifikasi"] == True].copy()
    hadith_q = sample_stratified_queries(qrels_h_ver, islamqa_df, max_n=300, seed=42)

    print(
        f"[Query Sets] islamqa_asli={len(asli_q)}, islamqa_parafrase={len(para_q)}, "
        f"quran={len(quran_q)}, hadith={len(hadith_q)}"
    )
    return {
        "islamqa_asli": asli_q,
        "islamqa_parafrase": para_q,
        "islamqa_all": all_iq,
        "quran": quran_q,
        "hadith": hadith_q,
    }


def doc_title(corpus_name: str, df: pd.DataFrame, doc_id: str) -> str:
    if doc_id not in df.index:
        return doc_id
    r = df.loc[doc_id]
    if corpus_name == "islamqa":
        return str(r["judul"])[:120]
    if corpus_name == "quran":
        return f"QS {r['surah_name']} ({r['surah']}:{r['ayah']}): {str(r['text_id'])[:95]}..."
    return f"{r['doc_id']} ({r['grade']}): {str(r['text_id'])[:95]}..."


def composite_score(mrr: float, ndcg: float, recall10: float) -> float:
    return 0.40 * mrr + 0.30 * ndcg + 0.30 * recall10


# ---------------------------------------------------------------- Charts
def generate_charts(summary_df: pd.DataFrame, long_df: pd.DataFrame, ablation_df: pd.DataFrame) -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#cbd5e1",
        "axes.grid": True,
        "grid.alpha": 0.3,
    })

    # 1. EDA Corpus Distribution
    stats_path = OUTPUTS_DIR / "data_collection_stats.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))

        # Panel A: IslamQA 11 categories
        cats = stats["islamqa"]["category_distribution"]
        cat_items = sorted(cats.items(), key=lambda x: x[1])
        axes[0].barh([c[:28] for c, _ in cat_items], [v for _, v in cat_items], color="#0f766e")
        axes[0].set_title(f"IslamQA ID ({stats['islamqa']['clean_documents']:,} Artikel)")
        axes[0].set_xlabel("Jumlah Dokumen")

        # Panel B: Al-Qur'an ID Makkiyah vs Madaniyah
        rev = stats["quran"]["revelation_distribution"]
        axes[1].bar(list(rev.keys()), list(rev.values()), color=["#115e59", "#ca8a04"], width=0.55)
        for i, (k, v) in enumerate(rev.items()):
            axes[1].text(i, v + 80, f"{v:,}", ha="center", fontweight="bold")
        axes[1].set_title(f"Al-Qur'an ID ({stats['quran']['clean_verses']:,} Ayat)")
        axes[1].set_ylabel("Jumlah Ayat")
        axes[1].set_ylim(0, max(rev.values()) * 1.15)

        # Panel C: Hadis ID Raw vs Bersih per Kitab
        bk = stats["hadith"]["book_breakdown"]
        names = [b["book_name"].replace("Sahih ", "").replace("Sunan ", "").replace("Jami' ", "") for b in bk]
        raw_vals = [b["raw_count"] for b in bk]
        clean_vals = [b["clean_count"] for b in bk]
        x = np.arange(len(names))
        w = 0.38
        axes[2].bar(x - w / 2, raw_vals, w, label="Mentah", color="#94a3b8")
        axes[2].bar(x + w / 2, clean_vals, w, label="Bersih (ID)", color="#0d9488")
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(names, rotation=18, ha="right")
        axes[2].set_title(f"Hadis ID ({stats['hadith']['clean_hadiths']:,} Bersih)")
        axes[2].set_ylabel("Jumlah Hadis")
        axes[2].legend()

        fig.suptitle("Analisis Eksplorasi & Distribusi 3 Korpus Bahasa Indonesia AL-MIZAN v2", fontweight="bold", y=1.02)
        fig.tight_layout()
        fig.savefig(OUTPUTS_DIR / "eda_corpus_distribution.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # 2. Comparison 12 Methods Overall (Composite & MRR@10)
    df_s = summary_df.sort_values("macro_composite", ascending=True)
    cat_colors = {
        "1. Leksikal / Sparse": "#64748b",
        "2. Distributional & Neural Sparse": "#d97706",
        "3. Dense Bi-Encoder": "#0d9488",
        "4. Hybrid Fusion & Reranking": "#064e3b",
    }
    colors = [cat_colors.get(c, "#0f766e") for c in df_s["kategori"]]
    fig, ax = plt.subplots(figsize=(12, 6.5))
    y = np.arange(len(df_s))
    ax.barh(y - 0.18, df_s["macro_mrr10"], height=0.35, color=colors, alpha=0.95, label="Macro MRR@10")
    ax.barh(y + 0.18, df_s["macro_ndcg10"], height=0.35, color="#ca8a04", alpha=0.80, label="Macro nDCG@10")
    ax.set_yticks(y)
    ax.set_yticklabels(df_s["label"])
    for idx, (_, row) in enumerate(df_s.iterrows()):
        ax.text(
            max(row["macro_mrr10"], row["macro_ndcg10"]) + 0.008,
            idx,
            f"Comp: {row['macro_composite']:.3f}",
            va="center",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.set_xlabel("Skor Metrik (0.0 – 1.0)")
    ax.set_xlim(0, max(df_s["macro_mrr10"].max(), df_s["macro_ndcg10"].max()) + 0.14)
    ax.set_title("Perbandingan 12 Metode Retrieval Bahasa Indonesia (Macro Average 3 Dataset)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "eval_retrieval_12metode.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. Per-Dataset Comparison Heatmap / Grouped
    datasets_order = ["islamqa_asli", "islamqa_parafrase", "quran", "hadith"]
    ds_labels = ["IslamQA Asli", "IslamQA Parafrase", "Al-Qur'an ID", "Hadis ID"]
    piv = long_df.pivot(index="method", columns="dataset", values="mrr_10")
    order_methods = summary_df.sort_values("macro_composite", ascending=False)["method"].tolist()
    piv = piv.loc[order_methods, datasets_order]
    labels_y = [METHOD_INFO[m][0] for m in order_methods]

    fig, ax = plt.subplots(figsize=(10, 6.5))
    im = ax.imshow(piv.values, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(np.arange(len(ds_labels)))
    ax.set_xticklabels(ds_labels, fontweight="bold")
    ax.set_yticks(np.arange(len(labels_y)))
    ax.set_yticklabels(labels_y)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            val = piv.values[i, j]
            txt_color = "white" if val > piv.values.max() * 0.55 else "#0f172a"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", color=txt_color, fontsize=9, fontweight="bold")
    ax.set_title("Perbandingan MRR@10 Tiap Metode pada Masing-Masing Dataset Bahasa Indonesia")
    fig.colorbar(im, ax=ax, label="MRR@10")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "eval_retrieval_per_dataset.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 4. Improving Comparison Chart
    if not ablation_df.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.arange(len(ablation_df))
        w = 0.26
        ax.bar(x - w, ablation_df["macro_mrr10"], w, label="Macro MRR@10", color="#0f766e")
        ax.bar(x, ablation_df["macro_ndcg10"], w, label="Macro nDCG@10", color="#ca8a04")
        ax.bar(x + w, ablation_df["macro_recall10"], w, label="Macro Recall@10", color="#1e293b")
        ax.set_xticks(x)
        ax.set_xticklabels(ablation_df["config"], rotation=12, ha="right")
        ax.set_ylabel("Skor Rata-Rata")
        ax.set_title("Analisis Improving: Dari Leksikal -> RRF Setara -> Fusion Berbobot -> Cross-Encoder")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUTS_DIR / "eval_improving_comparison.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    corpora = load_corpora()
    query_sets = build_query_sets(corpora)

    # Evaluate Stage-1 9 Methods first
    stage1_methods = [
        "tfidf", "bm25", "bm25plus",
        "word2vec", "doc2vec", "splade",
        "e5_small", "nomic_v2", "bge_m3",
    ]
    dense_candidates = ["e5_small", "nomic_v2", "bge_m3"]

    long_rows = []
    method_macro = {}
    per_query_store: dict[tuple[str, str], list[dict]] = {}

    corpus_map = {
        "islamqa_asli": "islamqa",
        "islamqa_parafrase": "islamqa",
        "islamqa_all": "islamqa",
        "quran": "quran",
        "hadith": "hadith",
    }

    def run_method(
        method_key: str,
        label: str,
        cat: str,
        custom_builders: dict | None = None,
        extra_lat_by_ds: dict[str, float] | None = None,
    ):
        print(f"\n>>> Evaluasi [{method_key}] ({label})...")
        ds_results = {}
        extra_lat_by_ds = extra_lat_by_ds or {}
        # Cache islamqa_all by evaluating asli + parafrase once
        for ds_name in ["islamqa_asli", "islamqa_parafrase", "quran", "hadith"]:
            cname = corpus_map[ds_name]
            ret = custom_builders[cname] if custom_builders else build_retriever(method_key, cname, corpora[cname])
            agg, pq = evaluate_query_set(ret, query_sets[ds_name], k=10, extra_latency_ms=extra_lat_by_ds.get(ds_name, 0.0))
            ds_results[ds_name] = agg
            per_query_store[(method_key, ds_name)] = pq
            long_rows.append({"method": method_key, "label": label, "kategori": cat, "dataset": ds_name, **agg})
            print(
                f"  {ds_name:18s} | R@5={agg['recall_5']:.4f} R@10={agg['recall_10']:.4f} "
                f"MRR@10={agg['mrr_10']:.4f} nDCG@10={agg['ndcg_10']:.4f} "
                f"MAP@10={agg['map_10']:.4f} Lat={agg['latency_ms']:.1f}ms"
            )

        # Compute islamqa_all from combined asli + parafrase per-query results
        pq_all = per_query_store[(method_key, "islamqa_asli")] + per_query_store[(method_key, "islamqa_parafrase")]
        per_query_store[(method_key, "islamqa_all")] = pq_all
        agg_all = {
            m: float(np.mean([r[m] for r in pq_all]))
            for m in ["recall_5", "recall_10", "mrr_10", "ndcg_10", "map_10", "latency_ms"]
        }
        ds_results["islamqa_all"] = agg_all
        long_rows.append({"method": method_key, "label": label, "kategori": cat, "dataset": "islamqa_all", **agg_all})

        macro_r5 = float(np.mean([ds_results[d]["recall_5"] for d in ["islamqa_all", "quran", "hadith"]]))
        macro_r10 = float(np.mean([ds_results[d]["recall_10"] for d in ["islamqa_all", "quran", "hadith"]]))
        macro_mrr = float(np.mean([ds_results[d]["mrr_10"] for d in ["islamqa_all", "quran", "hadith"]]))
        macro_ndcg = float(np.mean([ds_results[d]["ndcg_10"] for d in ["islamqa_all", "quran", "hadith"]]))
        macro_map = float(np.mean([ds_results[d]["map_10"] for d in ["islamqa_all", "quran", "hadith"]]))
        macro_lat = float(np.mean([ds_results[d]["latency_ms"] for d in ["islamqa_all", "quran", "hadith"]]))
        comp = composite_score(macro_mrr, macro_ndcg, macro_r10)

        method_macro[method_key] = {
            "method": method_key,
            "label": label,
            "kategori": cat,
            "islamqa_asli_mrr10": ds_results["islamqa_asli"]["mrr_10"],
            "islamqa_para_mrr10": ds_results["islamqa_parafrase"]["mrr_10"],
            "islamqa_all_mrr10": ds_results["islamqa_all"]["mrr_10"],
            "islamqa_all_r10": ds_results["islamqa_all"]["recall_10"],
            "quran_mrr10": ds_results["quran"]["mrr_10"],
            "quran_r10": ds_results["quran"]["recall_10"],
            "hadith_mrr10": ds_results["hadith"]["mrr_10"],
            "hadith_r10": ds_results["hadith"]["recall_10"],
            "macro_r5": macro_r5,
            "macro_r10": macro_r10,
            "macro_mrr10": macro_mrr,
            "macro_ndcg10": macro_ndcg,
            "macro_map10": macro_map,
            "macro_composite": comp,
            "avg_latency_ms": macro_lat,
        }
        print(
            f"  [MACRO 3-DS] MRR={macro_mrr:.4f} | nDCG={macro_ndcg:.4f} | R@10={macro_r10:.4f} "
            f"| Composite={comp:.4f} | Lat={macro_lat:.1f}ms"
        )

    ds_latency_map: dict[tuple[str, str], float] = {}
    for m in stage1_methods:
        lbl, cat = METHOD_INFO[m]
        run_method(m, lbl, cat)
        for d in ["islamqa_asli", "islamqa_parafrase", "islamqa_all", "quran", "hadith"]:
            vals = [r["latency_ms"] for r in per_query_store[(m, d)]]
            ds_latency_map[(m, d)] = float(np.mean(vals))
        if m == "nomic_v2":
            try:
                import ollama
                ollama.embed(model=NOMIC_MODEL, input=["done"], keep_alive=0)
            except Exception:
                pass
        if m in ("splade", "e5_small", "bge_m3"):
            release_gpu_models()

    best_dense = max(dense_candidates, key=lambda m: method_macro[m]["macro_composite"])
    print(f"\n[Selection] Best Single Dense Model = {best_dense} (Composite={method_macro[best_dense]['macro_composite']:.4f})")

    # Method 10: Hybrid RRF (BM25 + Best Dense) — add base stage latencies (unbiased against _CachedSearch)
    hyb_rrf_builders = {
        cname: build_retriever("hybrid_rrf", cname, corpora[cname], best_dense_method=best_dense)
        for cname in ["islamqa", "quran", "hadith"]
    }
    hyb_rrf_extra = {
        d: ds_latency_map[("bm25", d)] + ds_latency_map[(best_dense, d)]
        for d in ["islamqa_asli", "islamqa_parafrase", "quran", "hadith"]
    }
    run_method(
        "hybrid_rrf",
        f"Hybrid RRF (BM25 + {METHOD_INFO[best_dense][0]})",
        METHOD_INFO["hybrid_rrf"][1],
        hyb_rrf_builders,
        extra_lat_by_ds=hyb_rrf_extra,
    )

    # Method 11: Improving Ablation — Weighted 3-Way Hybrid (BM25+ + SPLADE + Best Dense)
    weight_configs = [
        ("W1 (0.15, 0.25, 0.60)", (0.15, 0.25, 0.60)),
        ("W2 (0.10, 0.20, 0.70)", (0.10, 0.20, 0.70)),
        ("W3 (0.20, 0.20, 0.60)", (0.20, 0.20, 0.60)),
    ]
    ablation_rows = [
        {
            "config": "BM25+ (Baseline Leksikal)",
            "macro_mrr10": method_macro["bm25plus"]["macro_mrr10"],
            "macro_ndcg10": method_macro["bm25plus"]["macro_ndcg10"],
            "macro_recall10": method_macro["bm25plus"]["macro_r10"],
            "macro_composite": method_macro["bm25plus"]["macro_composite"],
        },
        {
            "config": f"Hybrid RRF Setara (BM25+{best_dense})",
            "macro_mrr10": method_macro["hybrid_rrf"]["macro_mrr10"],
            "macro_ndcg10": method_macro["hybrid_rrf"]["macro_ndcg10"],
            "macro_recall10": method_macro["hybrid_rrf"]["macro_r10"],
            "macro_composite": method_macro["hybrid_rrf"]["macro_composite"],
        },
    ]

    best_w_cfg = None
    best_w_comp = -1.0
    best_w_builders = None
    for cfg_label, weights in weight_configs:
        print(f"\n[Improving Ablation] Menguji Weighted 3-Way {cfg_label}...")
        builders = {
            cname: WeightedHybridRetriever(
                [
                    build_retriever("bm25plus", cname, corpora[cname]),
                    build_retriever("splade", cname, corpora[cname]),
                    build_retriever(best_dense, cname, corpora[cname]),
                ],
                weights=list(weights),
            )
            for cname in ["islamqa", "quran", "hadith"]
        }
        ds_scores = {}
        for ds_name in ["islamqa_asli", "islamqa_parafrase", "quran", "hadith"]:
            cname = corpus_map[ds_name]
            agg, _ = evaluate_query_set(builders[cname], query_sets[ds_name], k=10)
            ds_scores[ds_name] = agg
        iq_r10 = 0.5 * (ds_scores["islamqa_asli"]["recall_10"] + ds_scores["islamqa_parafrase"]["recall_10"])
        iq_mrr = 0.5 * (ds_scores["islamqa_asli"]["mrr_10"] + ds_scores["islamqa_parafrase"]["mrr_10"])
        iq_ndcg = 0.5 * (ds_scores["islamqa_asli"]["ndcg_10"] + ds_scores["islamqa_parafrase"]["ndcg_10"])
        m_r10 = float(np.mean([iq_r10, ds_scores["quran"]["recall_10"], ds_scores["hadith"]["recall_10"]]))
        m_mrr = float(np.mean([iq_mrr, ds_scores["quran"]["mrr_10"], ds_scores["hadith"]["mrr_10"]]))
        m_ndcg = float(np.mean([iq_ndcg, ds_scores["quran"]["ndcg_10"], ds_scores["hadith"]["ndcg_10"]]))
        comp = composite_score(m_mrr, m_ndcg, m_r10)
        ablation_rows.append({
            "config": f"Weighted 3-Way {cfg_label}",
            "macro_mrr10": m_mrr,
            "macro_ndcg10": m_ndcg,
            "macro_recall10": m_r10,
            "macro_composite": comp,
        })
        print(f"  -> Composite={comp:.4f} (MRR={m_mrr:.4f}, nDCG={m_ndcg:.4f}, R@10={m_r10:.4f})")
        if comp > best_w_comp:
            best_w_comp = comp
            best_w_cfg = (cfg_label, weights)
            best_w_builders = builders

    print(f"\n[Selection] Best Weighted 3-Way = {best_w_cfg[0]} (Composite={best_w_comp:.4f})")
    w3_extra = {
        d: ds_latency_map[("bm25plus", d)] + ds_latency_map[("splade", d)] + ds_latency_map[(best_dense, d)]
        for d in ["islamqa_asli", "islamqa_parafrase", "quran", "hadith"]
    }
    run_method(
        "hybrid_weighted_3way",
        f"Weighted 3-Way Hybrid {best_w_cfg[1]}",
        METHOD_INFO["hybrid_weighted_3way"][1],
        best_w_builders,
        extra_lat_by_ds=w3_extra,
    )
    for d in ["islamqa_asli", "islamqa_parafrase", "quran", "hadith"]:
        ds_latency_map[("hybrid_weighted_3way", d)] = float(
            np.mean([r["latency_ms"] for r in per_query_store[("hybrid_weighted_3way", d)]])
        )

    # Method 12: Cross-Encoder Reranking on Top-50 of strongest Stage-1 base
    # Release Stage-1 GPU models first so CrossEncoder fits comfortably on 6GB VRAM (base results are already cached!)
    release_gpu_models()
    stage1_best = max(
        [best_dense, "hybrid_weighted_3way"],
        key=lambda m: method_macro[m]["macro_composite"],
    )
    print(f"\n[Rerank] Base kandidat Top-50 = {stage1_best}")
    base_map = best_w_builders if stage1_best == "hybrid_weighted_3way" else {
        cname: build_retriever(best_dense, cname, corpora[cname]) for cname in ["islamqa", "quran", "hadith"]
    }
    rerank_builders = {
        cname: RerankRetriever(base_map[cname], corpora[cname]["search_text"], depth=50)
        for cname in ["islamqa", "quran", "hadith"]
    }
    rerank_extra = {
        d: ds_latency_map[(stage1_best, d)]
        for d in ["islamqa_asli", "islamqa_parafrase", "quran", "hadith"]
    }
    run_method(
        "rerank",
        f"Cross-Encoder Rerank (mmarco-MiniLM / {stage1_best})",
        METHOD_INFO["rerank"][1],
        rerank_builders,
        extra_lat_by_ds=rerank_extra,
    )
    release_gpu_models()
    ablation_rows.append({
        "config": f"Cross-Encoder Rerank ({stage1_best})",
        "macro_mrr10": method_macro["rerank"]["macro_mrr10"],
        "macro_ndcg10": method_macro["rerank"]["macro_ndcg10"],
        "macro_recall10": method_macro["rerank"]["macro_r10"],
        "macro_composite": method_macro["rerank"]["macro_composite"],
    })

    # Save CSV outputs
    summary_df = pd.DataFrame(list(method_macro.values())).sort_values("macro_composite", ascending=False)
    long_df = pd.DataFrame(long_rows)
    ablation_df = pd.DataFrame(ablation_rows)

    summary_df.to_csv(OUTPUTS_DIR / "eval_retrieval_metode.csv", index=False, encoding="utf-8")
    long_df.to_csv(OUTPUTS_DIR / "eval_retrieval_per_dataset.csv", index=False, encoding="utf-8")
    ablation_df.to_csv(OUTPUTS_DIR / "eval_improving_ablation.csv", index=False, encoding="utf-8")

    # Winner overall
    best_overall = summary_df.iloc[0]["method"]

    # Generate structured Benar & Salah examples for ALL 3 datasets
    examples_out = {}
    key_methods = ["bm25", "doc2vec", "splade", best_dense, best_overall]
    # Deduplicate preserving order if best_overall == best_dense
    key_methods = list(dict.fromkeys(key_methods))

    for ex_ds in ["islamqa_parafrase", "islamqa_asli", "quran", "hadith"]:
        cname = corpus_map[ex_ds]
        df_c = corpora[cname]
        q_lookup = {q["query_id"]: q for q in query_sets[ex_ds]}
        pq_best = per_query_store[(best_overall, ex_ds)]
        pq_by_method = {m: {r["query_id"]: r for r in per_query_store[(m, ex_ds)]} for m in key_methods}

        benar = [r for r in pq_best if r["hit_rank"] is not None and r["hit_rank"] <= 5]
        salah = [r for r in pq_best if r["hit_rank"] is None or r["hit_rank"] > 5]
        # Prefer cases where best_overall succeeded while bm25 failed for insightful comparison
        benar.sort(key=lambda r: (
            0 if (pq_by_method["bm25"][r["query_id"]]["hit_rank"] is None) else 1,
            r["hit_rank"] or 99,
        ))
        chosen = [(True, r) for r in benar[:5]] + [(False, r) for r in salah[:5]]

        ex_list = []
        for is_ok, r in chosen:
            qid = r["query_id"]
            q_info = q_lookup[qid]
            m_details = {}
            for m in key_methods:
                mr = pq_by_method[m][qid]
                m_details[m] = {
                    "top5_ids": mr["top5_ids"],
                    "top5_scores": mr["top5_scores"],
                    "top5_titles": [doc_title(cname, df_c, d) for d in mr["top5_ids"]],
                    "hit_rank": mr["hit_rank"],
                    "status": "Benar" if (mr["hit_rank"] is not None and mr["hit_rank"] <= 5) else "Salah",
                }
            ex_list.append({
                "query_id": qid,
                "query_text": q_info["query_text"],
                "jenis": q_info["jenis"],
                "best_status": "Benar" if is_ok else "Salah",
                "ground_truth_ids": q_info["relevant_ids"],
                "ground_truth_titles": [doc_title(cname, df_c, d) for d in q_info["relevant_ids"][:5]],
                "methods": m_details,
            })
        examples_out[ex_ds] = ex_list

    examples_payload = {
        "best_dense": best_dense,
        "best_weighted_weights": list(best_w_cfg[1]),
        "rerank_base": stage1_best,
        "best_overall": best_overall,
        "examples": examples_out,
    }
    (OUTPUTS_DIR / "eval_retrieval_examples.json").write_text(
        json.dumps(examples_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    generate_charts(summary_df, long_df, ablation_df)

    print("\n========================================================")
    print("RINGKASAN HASIL 12 METODE RETRIEVAL (MACRO 3 DATASET)")
    print("========================================================")
    cols_show = ["method", "islamqa_asli_mrr10", "islamqa_para_mrr10", "quran_mrr10", "hadith_mrr10", "macro_mrr10", "macro_ndcg10", "macro_r10", "macro_composite", "avg_latency_ms"]
    print(summary_df[cols_show].to_string(index=False))
    print(f"\nPemenang Overall Retriever: {best_overall} (best_dense={best_dense}, best_weighted={best_w_cfg[0]})")


if __name__ == "__main__":
    main()
