"""Eksperimen Improving Tahap Lanjutan: Multi-View Weighted Ensemble
Menggabungkan nomic-embed-text-v2-moe + BAAI/bge-m3 + BM25+ menggunakan indeks tersimpan.
Menghasilkan pembaruan:
- outputs/eval_improving_ablation.csv
- outputs/eval_improving_multiview.json
- outputs/eval_improving_comparison.png
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import ollama
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from islamqa_rag.config import HF_CACHE, NOMIC_MODEL, OUTPUTS_DIR
from islamqa_rag.data import load_corpora
from islamqa_rag.pipeline import build_retriever
from islamqa_rag.retrievers import WeightedHybridRetriever, release_gpu_models
from run_retrieval_benchmark_id import build_query_sets, composite_score, evaluate_query_set

os.environ.setdefault("HF_HOME", str(HF_CACHE))


def main() -> None:
    corpora = load_corpora()
    query_sets = build_query_sets(corpora)

    # Pre-warm cache depth=100 for nomic_v2, bge_m3, bm25plus, then release GPU VRAM
    base_rets: dict[tuple[str, str], object] = {}
    for m_key in ["bm25plus", "nomic_v2", "bge_m3"]:
        print(f"[Warm Cache] Memuat {m_key}...")
        for ds_name, cname in [
            ("islamqa_asli", "islamqa"),
            ("islamqa_parafrase", "islamqa"),
            ("quran", "quran"),
            ("hadith", "hadith"),
        ]:
            if (m_key, cname) not in base_rets:
                base_rets[(m_key, cname)] = build_retriever(m_key, cname, corpora[cname])
            ret = base_rets[(m_key, cname)]
            for q in query_sets[ds_name]:
                ret.search(q["query_text"], k=100)
        if m_key == "nomic_v2":
            try:
                ollama.embed(model=NOMIC_MODEL, input=["done"], keep_alive=0)
            except Exception:
                pass
        if m_key == "bge_m3":
            release_gpu_models()

    # Load measured single-retriever latencies from eval_retrieval_per_dataset.csv
    long_df = pd.read_csv(OUTPUTS_DIR / "eval_retrieval_per_dataset.csv")
    lat_map = {
        (r["method"], r["dataset"]): float(r["latency_ms"])
        for _, r in long_df.iterrows()
    }

    configs = [
        ("MV1 (0.45 Nomic + 0.45 BGE-M3 + 0.10 BM25+)", ["nomic_v2", "bge_m3", "bm25plus"], [0.45, 0.45, 0.10]),
        ("MV2 (0.45 Nomic + 0.40 BGE-M3 + 0.15 BM25+)", ["nomic_v2", "bge_m3", "bm25plus"], [0.45, 0.40, 0.15]),
        ("MV3 (0.50 Nomic + 0.50 BGE-M3)", ["nomic_v2", "bge_m3"], [0.50, 0.50]),
    ]

    mv_results = {}
    mv_ablation_rows = []
    ds_corpus = {"islamqa_asli": "islamqa", "islamqa_parafrase": "islamqa", "quran": "quran", "hadith": "hadith"}

    for label, members, weights in configs:
        print(f"\n>>> Menguji Multi-View: {label}...")
        per_ds = {}
        for ds_name in ["islamqa_asli", "islamqa_parafrase", "quran", "hadith"]:
            cname = ds_corpus[ds_name]
            hyb = WeightedHybridRetriever([base_rets[(m, cname)] for m in members], weights=weights, depth=100)
            extra_lat = sum(lat_map.get((m, ds_name), 0.0) for m in members)
            agg, _ = evaluate_query_set(hyb, query_sets[ds_name], k=10, extra_latency_ms=extra_lat)
            per_ds[ds_name] = agg
            print(
                f"  {ds_name:18s} | R@10={agg['recall_10']:.4f} MRR@10={agg['mrr_10']:.4f} "
                f"nDCG@10={agg['ndcg_10']:.4f} Lat={agg['latency_ms']:.1f}ms"
            )

        agg_iq = {
            k: 0.5 * (per_ds["islamqa_asli"][k] + per_ds["islamqa_parafrase"][k])
            for k in ["recall_5", "recall_10", "mrr_10", "ndcg_10", "map_10", "latency_ms"]
        }
        per_ds["islamqa_all"] = agg_iq
        m_mrr = float(np.mean([per_ds[d]["mrr_10"] for d in ["islamqa_all", "quran", "hadith"]]))
        m_ndcg = float(np.mean([per_ds[d]["ndcg_10"] for d in ["islamqa_all", "quran", "hadith"]]))
        m_r10 = float(np.mean([per_ds[d]["recall_10"] for d in ["islamqa_all", "quran", "hadith"]]))
        comp = composite_score(m_mrr, m_ndcg, m_r10)
        print(f"  [MACRO 3-DS] MRR={m_mrr:.4f} | nDCG={m_ndcg:.4f} | R@10={m_r10:.4f} | Composite={comp:.4f}")

        mv_results[label] = {
            "weights": dict(zip(members, weights)),
            "per_dataset": per_ds,
            "macro_mrr10": round(m_mrr, 6),
            "macro_ndcg10": round(m_ndcg, 6),
            "macro_recall10": round(m_r10, 6),
            "macro_composite": round(comp, 6),
        }
        mv_ablation_rows.append({
            "config": label,
            "macro_mrr10": m_mrr,
            "macro_ndcg10": m_ndcg,
            "macro_recall10": m_r10,
            "macro_composite": comp,
        })

    # Merge into eval_improving_ablation.csv (avoid duplicating MV rows if re-run)
    ab_path = OUTPUTS_DIR / "eval_improving_ablation.csv"
    ab_df = pd.read_csv(ab_path)
    ab_df = ab_df[~ab_df["config"].str.startswith("MV")].copy()
    ab_df = pd.concat([ab_df, pd.DataFrame(mv_ablation_rows)], ignore_index=True)
    ab_df.to_csv(ab_path, index=False, encoding="utf-8")

    (OUTPUTS_DIR / "eval_improving_multiview.json").write_text(
        json.dumps(mv_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Regenerate eval_improving_comparison.png highlighting key progression
    key_configs = [
        "BM25+ (Baseline Leksikal)",
        "Hybrid RRF Setara (BM25+nomic_v2)",
        "Weighted 3-Way W2 (0.10, 0.20, 0.70)",
        mv_ablation_rows[0]["config"],
        mv_ablation_rows[1]["config"],
        mv_ablation_rows[2]["config"],
    ]
    plot_df = ab_df[ab_df["config"].isin(key_configs)].copy()
    plot_df["short"] = [
        c.replace(" (Baseline Leksikal)", "\n(Baseline)")
        .replace(" Setara (BM25+nomic_v2)", "\n(Setara)")
        .replace("Weighted 3-Way W2 (0.10, 0.20, 0.70)", "Weighted 3-Way\n(BM25++SPLADE+Nomic)")
        .replace("MV1 (0.45 Nomic + 0.45 BGE-M3 + 0.10 BM25+)", "Multi-View MV1\n(0.45/0.45/0.10)")
        .replace("MV2 (0.45 Nomic + 0.40 BGE-M3 + 0.15 BM25+)", "Multi-View MV2\n(0.45/0.40/0.15)")
        .replace("MV3 (0.50 Nomic + 0.50 BGE-M3)", "Multi-View MV3\n(0.50/0.50)")
        for c in plot_df["config"]
    ]

    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#cbd5e1", "axes.grid": True, "grid.alpha": 0.28})
    fig, ax = plt.subplots(figsize=(12, 5.2))
    x = np.arange(len(plot_df))
    w = 0.25
    ax.bar(x - w, plot_df["macro_mrr10"], w, label="Macro MRR@10", color="#0f766e")
    ax.bar(x, plot_df["macro_ndcg10"], w, label="Macro nDCG@10", color="#ca8a04")
    ax.bar(x + w, plot_df["macro_recall10"], w, label="Macro Recall@10", color="#1e293b")
    for idx, (_, row) in enumerate(plot_df.iterrows()):
        ax.text(idx, max(row["macro_mrr10"], row["macro_ndcg10"], row["macro_recall10"]) + 0.012,
                f"Comp: {row['macro_composite']:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["short"], fontsize=9)
    ax.set_ylim(0, max(plot_df["macro_recall10"].max(), 0.45) + 0.08)
    ax.set_ylabel("Skor Rata-Rata 3 Dataset")
    ax.set_title("Perkembangan Improving: Leksikal -> RRF Setara -> Weighted 3-Way -> Multi-View Ensemble", fontweight="bold")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "eval_improving_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("\n=== Ringkasan Ablasi Improving Lengkap ===")
    print(ab_df.to_string(index=False))


if __name__ == "__main__":
    main()
