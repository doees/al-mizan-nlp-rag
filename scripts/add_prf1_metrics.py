"""Hitung Precision@5, Recall@5, dan F1-Score@5 untuk seluruh 12 metode retrieval
serta seluruh konfigurasi Improving (termasuk Multi-View MV1-MV3).

Menggunakan indeks dan query set identik (seed=42) dari run_retrieval_benchmark_id.py,
memverifikasi konsistensi recall_5 terhadap outputs/eval_retrieval_per_dataset.csv,
lalu memperbarui:
- outputs/eval_retrieval_per_dataset.csv
- outputs/eval_retrieval_metode.csv
- outputs/eval_improving_ablation.csv
- outputs/selected_models.json
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import ollama
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from islamqa_rag.config import HF_CACHE, NOMIC_MODEL, OUTPUTS_DIR
from islamqa_rag.data import load_corpora
from islamqa_rag.pipeline import build_retriever
from islamqa_rag.retrievers import RerankRetriever, WeightedHybridRetriever, release_gpu_models
from run_retrieval_benchmark_id import METHOD_INFO, build_query_sets

os.environ.setdefault("HF_HOME", str(HF_CACHE))


def eval_prf1_at5(ranked_ids: list[str], relevant: set[str]) -> tuple[float, float, float]:
    top5 = ranked_ids[:5]
    hits_5 = sum(1 for d in top5 if d in relevant)
    p5 = hits_5 / 5.0
    r5 = hits_5 / len(relevant) if relevant else 0.0
    f1_5 = (2.0 * p5 * r5 / (p5 + r5)) if (p5 + r5) > 0 else 0.0
    return p5, r5, f1_5


def evaluate_prf1_set(retriever, queries: list[dict], k: int = 10) -> tuple[dict, list[dict]]:
    per_q = []
    for q in queries:
        res = retriever.search(q["query_text"], k=k)
        ranked_ids = [doc_id for doc_id, _ in res]
        p5, r5, f1_5 = eval_prf1_at5(ranked_ids, set(q["relevant_ids"]))
        per_q.append({"query_id": q["query_id"], "precision_5": p5, "recall_5": r5, "f1_5": f1_5})
    agg = {
        "precision_5": float(np.mean([x["precision_5"] for x in per_q])),
        "recall_5": float(np.mean([x["recall_5"] for x in per_q])),
        "f1_5": float(np.mean([x["f1_5"] for x in per_q])),
    }
    return agg, per_q


def macro_3ds(ds_map: dict[str, dict]) -> dict[str, float]:
    out = {}
    for col in ("precision_5", "recall_5", "f1_5"):
        out[col] = float(np.mean([ds_map[d][col] for d in ("islamqa_all", "quran", "hadith")]))
    return out


def main() -> None:
    corpora = load_corpora()
    query_sets = build_query_sets(corpora)
    corpus_map = {
        "islamqa_asli": "islamqa",
        "islamqa_parafrase": "islamqa",
        "quran": "quran",
        "hadith": "hadith",
    }

    existing_long = pd.read_csv(OUTPUTS_DIR / "eval_retrieval_per_dataset.csv")
    existing_r5 = {
        (r["method"], r["dataset"]): float(r["recall_5"])
        for _, r in existing_long.iterrows()
    }

    stage1_methods = [
        "tfidf", "bm25", "bm25plus",
        "word2vec", "doc2vec", "splade",
        "e5_small", "nomic_v2", "bge_m3",
    ]
    best_dense = "nomic_v2"

    ret_cache: dict[tuple[str, str], object] = {}
    per_ds_scores: dict[tuple[str, str], dict] = {}
    macro_scores: dict[str, dict] = {}

    def run_and_store(key: str, builders: dict[str, object], check_existing: bool = True) -> None:
        print(f">>> Evaluasi P/R/F1@5 [{key}]...")
        pq_iq_all: list[dict] = []
        ds_map: dict[str, dict] = {}
        for ds_name in ("islamqa_asli", "islamqa_parafrase", "quran", "hadith"):
            cname = corpus_map[ds_name]
            agg, pq = evaluate_prf1_set(builders[cname], query_sets[ds_name], k=10)
            ds_map[ds_name] = agg
            per_ds_scores[(key, ds_name)] = agg
            if ds_name in ("islamqa_asli", "islamqa_parafrase"):
                pq_iq_all.extend(pq)
            if check_existing and (key, ds_name) in existing_r5:
                diff = abs(agg["recall_5"] - existing_r5[(key, ds_name)])
                if diff > 1e-4:
                    raise RuntimeError(
                        f"Sanity check gagal untuk {key}/{ds_name}: "
                        f"recomputed r5={agg['recall_5']:.6f} vs existing={existing_r5[(key, ds_name)]:.6f}"
                    )

        agg_iq_all = {
            col: float(np.mean([x[col] for x in pq_iq_all]))
            for col in ("precision_5", "recall_5", "f1_5")
        }
        ds_map["islamqa_all"] = agg_iq_all
        per_ds_scores[(key, "islamqa_all")] = agg_iq_all
        if check_existing and (key, "islamqa_all") in existing_r5:
            diff = abs(agg_iq_all["recall_5"] - existing_r5[(key, "islamqa_all")])
            if diff > 1e-4:
                raise RuntimeError(
                    f"Sanity check gagal untuk {key}/islamqa_all: "
                    f"recomputed r5={agg_iq_all['recall_5']:.6f} vs existing={existing_r5[(key, 'islamqa_all')]:.6f}"
                )

        m = macro_3ds(ds_map)
        macro_scores[key] = m
        print(f"    Macro P@5={m['precision_5']:.4f} | R@5={m['recall_5']:.4f} | F1@5={m['f1_5']:.4f}")

    # 1. Stage-1 methods (warm top-100 cache; release GPU & Ollama cleanly between models)
    for m in stage1_methods:
        builders = {}
        for cname in ("islamqa", "quran", "hadith"):
            builders[cname] = build_retriever(m, cname, corpora[cname])
            ret_cache[(m, cname)] = builders[cname]
        run_and_store(m, builders, check_existing=True)
        if m == "nomic_v2":
            try:
                ollama.embed(model=NOMIC_MODEL, input=["done"], keep_alive=0)
            except Exception:
                pass
        if m in ("splade", "e5_small", "bge_m3"):
            release_gpu_models()

    # 2. Stage-2 Hybrid methods (all operate instantaneously via Stage-1 cached top-100!)
    hyb_rrf_builders = {
        cname: build_retriever("hybrid_rrf", cname, corpora[cname], best_dense_method=best_dense)
        for cname in ("islamqa", "quran", "hadith")
    }
    run_and_store("hybrid_rrf", hyb_rrf_builders, check_existing=True)

    # Weighted 3-Way W1, W2 (=hybrid_weighted_3way), W3
    ablation_prf1: dict[str, dict] = {
        "BM25+ (Baseline Leksikal)": macro_scores["bm25plus"],
        f"Hybrid RRF Setara (BM25+{best_dense})": macro_scores["hybrid_rrf"],
    }

    w_configs = [
        ("Weighted 3-Way W1 (0.15, 0.25, 0.60)", "w1_temp", (0.15, 0.25, 0.60)),
        ("Weighted 3-Way W2 (0.10, 0.20, 0.70)", "hybrid_weighted_3way", (0.10, 0.20, 0.70)),
        ("Weighted 3-Way W3 (0.20, 0.20, 0.60)", "w3_temp", (0.20, 0.20, 0.60)),
    ]
    for cfg_name, m_key, w_vals in w_configs:
        builders = {
            cname: WeightedHybridRetriever(
                [ret_cache[("bm25plus", cname)], ret_cache[("splade", cname)], ret_cache[(best_dense, cname)]],
                weights=list(w_vals),
            )
            for cname in ("islamqa", "quran", "hadith")
        }
        run_and_store(m_key, builders, check_existing=(m_key == "hybrid_weighted_3way"))
        ablation_prf1[cfg_name] = macro_scores[m_key]

    # Multi-View Ensemble MV1, MV2, MV3 (instant from cache!)
    mv_configs = [
        ("MV1 (0.45 Nomic + 0.45 BGE-M3 + 0.10 BM25+)", "mv1", ["nomic_v2", "bge_m3", "bm25plus"], [0.45, 0.45, 0.10]),
        ("MV2 (0.45 Nomic + 0.40 BGE-M3 + 0.15 BM25+)", "mv2", ["nomic_v2", "bge_m3", "bm25plus"], [0.45, 0.40, 0.15]),
        ("MV3 (0.50 Nomic + 0.50 BGE-M3)", "mv3", ["nomic_v2", "bge_m3"], [0.50, 0.50]),
    ]
    for cfg_name, m_key, members, w_vals in mv_configs:
        builders = {
            cname: WeightedHybridRetriever(
                [ret_cache[(mem, cname)] for mem in members],
                weights=w_vals,
                depth=100,
            )
            for cname in ("islamqa", "quran", "hadith")
        }
        run_and_store(m_key, builders, check_existing=False)
        ablation_prf1[cfg_name] = macro_scores[m_key]

    # 3. Cross-Encoder Rerank on nomic_v2 (Stage-1 GPU models are released so 6GB VRAM is clean)
    release_gpu_models()
    rerank_builders = {
        cname: RerankRetriever(ret_cache[(best_dense, cname)], corpora[cname]["search_text"], depth=50)
        for cname in ("islamqa", "quran", "hadith")
    }
    run_and_store("rerank", rerank_builders, check_existing=True)
    release_gpu_models()
    ablation_prf1[f"Cross-Encoder Rerank ({best_dense})"] = macro_scores["rerank"]

    # 4. Update outputs/eval_retrieval_per_dataset.csv
    existing_long["precision_5"] = [
        per_ds_scores[(r["method"], r["dataset"])]["precision_5"]
        for _, r in existing_long.iterrows()
    ]
    existing_long["f1_5"] = [
        per_ds_scores[(r["method"], r["dataset"])]["f1_5"]
        for _, r in existing_long.iterrows()
    ]
    col_order_long = [
        "method", "label", "kategori", "dataset",
        "precision_5", "recall_5", "f1_5",
        "recall_10", "mrr_10", "ndcg_10", "map_10", "latency_ms",
    ]
    existing_long[col_order_long].to_csv(OUTPUTS_DIR / "eval_retrieval_per_dataset.csv", index=False, encoding="utf-8")

    # 5. Update outputs/eval_retrieval_metode.csv
    summary_df = pd.read_csv(OUTPUTS_DIR / "eval_retrieval_metode.csv")
    summary_df["macro_p5"] = [macro_scores[m]["precision_5"] for m in summary_df["method"]]
    summary_df["macro_f1_5"] = [macro_scores[m]["f1_5"] for m in summary_df["method"]]
    col_order_sum = [
        "method", "label", "kategori",
        "islamqa_asli_mrr10", "islamqa_para_mrr10", "islamqa_all_mrr10", "islamqa_all_r10",
        "quran_mrr10", "quran_r10", "hadith_mrr10", "hadith_r10",
        "macro_p5", "macro_r5", "macro_f1_5",
        "macro_r10", "macro_mrr10", "macro_ndcg10", "macro_map10", "macro_composite", "avg_latency_ms",
    ]
    summary_df[col_order_sum].to_csv(OUTPUTS_DIR / "eval_retrieval_metode.csv", index=False, encoding="utf-8")

    # 6. Update outputs/eval_improving_ablation.csv
    ab_df = pd.read_csv(OUTPUTS_DIR / "eval_improving_ablation.csv")
    ab_df["macro_p5"] = [ablation_prf1[c]["precision_5"] for c in ab_df["config"]]
    ab_df["macro_r5"] = [ablation_prf1[c]["recall_5"] for c in ab_df["config"]]
    ab_df["macro_f1_5"] = [ablation_prf1[c]["f1_5"] for c in ab_df["config"]]
    col_order_ab = [
        "config", "macro_p5", "macro_r5", "macro_f1_5",
        "macro_mrr10", "macro_ndcg10", "macro_recall10", "macro_composite",
    ]
    ab_df[col_order_ab].to_csv(OUTPUTS_DIR / "eval_improving_ablation.csv", index=False, encoding="utf-8")

    # 7. Update outputs/selected_models.json
    sel_path = OUTPUTS_DIR / "selected_models.json"
    if sel_path.exists():
        sel = json.loads(sel_path.read_text(encoding="utf-8"))
        for item in sel.get("retrieval_benchmarks", []):
            m_k = item["method"]
            if m_k in macro_scores:
                item["macro_p5"] = round(macro_scores[m_k]["precision_5"], 4)
                item["macro_r5"] = round(macro_scores[m_k]["recall_5"], 4)
                item["macro_f1_5"] = round(macro_scores[m_k]["f1_5"], 4)
        for item in sel.get("improving_ablation", []):
            cfg = item["config"]
            if cfg in ablation_prf1:
                item["macro_p5"] = round(ablation_prf1[cfg]["precision_5"], 4)
                item["macro_r5"] = round(ablation_prf1[cfg]["recall_5"], 4)
                item["macro_f1_5"] = round(ablation_prf1[cfg]["f1_5"], 4)
        sel_path.write_text(json.dumps(sel, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n========================================================")
    print("VERIFIKASI SANITY CHECK LOLOS & P@5 / R@5 / F1@5 TERSIMPAN")
    print("========================================================")
    print(summary_df[["method", "macro_p5", "macro_r5", "macro_f1_5", "macro_mrr10", "macro_composite"]].to_string(index=False))
    print("\n--- Improving Ablation ---")
    print(ab_df[["config", "macro_p5", "macro_r5", "macro_f1_5", "macro_composite"]].to_string(index=False))


if __name__ == "__main__":
    main()
