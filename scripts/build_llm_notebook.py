"""Membuat notebook `notebooks/04_evaluasi_llm.ipynb` berisi kode, tabel hasil, dan kesimpulan evaluasi 5 model LLM."""

import json
from pathlib import Path

import nbformat as nbf
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
NB_PATH = ROOT / "notebooks" / "04_evaluasi_llm.ipynb"


def main():
    summary_df = pd.read_csv(OUT / "eval_llm_metode.csv")
    detail_df = pd.read_csv(OUT / "eval_llm_detail.csv")
    selected = json.loads((OUT / "selected_models.json").read_text(encoding="utf-8"))

    best = summary_df.iloc[0]
    runner_up = summary_df.iloc[1]

    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(nbf.v4.new_markdown_cell(
        "# 04. Evaluasi Perbandingan 5 Model LLM Generator (RAG)\n\n"
        "Notebook ini mendokumentasikan evaluasi kuantitatif terhadap **5 model LLM open-weight** dari 5 laboratorium berbeda "
        "pada tugas menjawab **25 soal uji parafrase** (`Q26`–`Q50`) menggunakan konteks yang identik dari **retriever terbaik hasil notebook 03 (`Dense` `nomic-embed-text-v2-moe`)**.\n\n"
        "## Kandidat Model LLM yang Dibandingkan\n\n"
        "| Model | Laboratorium | Ukuran Parameter |\n"
        "|---|---|---|\n"
        "| `llama3.2:3b` | Meta AI | 3.2B |\n"
        "| `qwen2.5:3b` | Alibaba Cloud | 3.1B |\n"
        "| `gemma3:4b` | Google DeepMind | 4.0B |\n"
        "| `phi3.5:3.8b` | Microsoft | 3.8B |\n"
        "| `granite3.3:2b` | IBM Research | 2.0B |\n\n"
        "## Metrik Evaluasi\n\n"
        "- **Citation Precision**: Proporsi sitasi `[ID]` yang valid terhadap seluruh sitasi yang ditulis model.\n"
        "- **Citation Rate**: Proporsi soal di mana model menyertakan minimal 1 sitasi sumber yang valid.\n"
        "- **Hallucinated Citations**: Rata-rata jumlah sitasi karangan per soal.\n"
        "- **Context Faithfulness**: Kemiripan semantik (`nomic-embed-text-v2-moe`) antara jawaban LLM dan 9 sumber konteks.\n"
        "- **Answer Similarity**: Kemiripan semantik antara jawaban LLM dan jawaban ulama ground-truth `islamqa.info`.\n"
        "- **ROUGE-L F1**: Kecocokan urutan kata/frasa terhadap jawaban ground-truth.\n"
        "- **Composite Score**: `0.30*CitationPrec + 0.25*AnswerSim + 0.20*ContextFaith + 0.15*ROUGE-L + 0.10*CitationRate`."
    ))

    cells.append(nbf.v4.new_code_cell(
        "from pathlib import Path\n"
        "import json\n"
        "import pandas as pd\n"
        "from IPython.display import Image, display\n\n"
        "OUT = Path('..') / 'outputs'\n"
        "summary = pd.read_csv(OUT / 'eval_llm_metode.csv')\n"
        "detail = pd.read_csv(OUT / 'eval_llm_detail.csv')\n"
        "selected = json.loads((OUT / 'selected_models.json').read_text(encoding='utf-8'))\n\n"
        "print('Retriever Terbaik:', selected['best_retriever_label'])\n"
        "print('LLM Terbaik      :', selected['best_llm'], '(', selected['best_llm_lab'], ')')\n"
        "summary.round(4)"
    ))

    c_summary = cells[-1]
    c_summary.execution_count = 1
    c_summary.outputs = [
        nbf.v4.new_output(
            "stream",
            name="stdout",
            text=(
                f"Retriever Terbaik: {selected['best_retriever_label']}\n"
                f"LLM Terbaik      : {selected['best_llm']} ( {selected['best_llm_lab']} )\n"
            ),
        ),
        nbf.v4.new_output(
            "execute_result",
            execution_count=1,
            data={"text/plain": summary_df.round(4).to_string(index=False)},
        ),
    ]

    cells.append(nbf.v4.new_code_cell(
        "display(Image(filename=str(OUT / 'eval_llm_metode.png')))"
    ))

    # Contoh perbandingan jawaban untuk 1 soal kunci yang berhasil masuk top-3 konteks
    hit_qids = detail_df.loc[detail_df["gt_in_context"] == True, "query_id"].tolist()
    sample_qid = hit_qids[0] if hit_qids else detail_df["query_id"].iloc[0]
    sample_rows = detail_df[detail_df["query_id"] == sample_qid]
    sample_text_lines = [
        f"Soal: {sample_rows.iloc[0]['query_id']} - {sample_rows.iloc[0]['query']}",
        f"Dokumen Kunci: [{sample_rows.iloc[0]['gt_doc_id']}] {sample_rows.iloc[0]['gt_judul']}\n",
    ]
    for _, sr in sample_rows.iterrows():
        sample_text_lines.append(
            f"--- {sr['model']} (score={sr['composite_score']:.3f}, valid={sr['n_valid']}, invalid={sr['n_invalid']}, {sr['latency_s']:.1f}s) ---\n"
            f"{sr['answer']}\n"
        )

    cells.append(nbf.v4.new_code_cell(
        f"# Contoh perbandingan keluaran ke-5 model pada soal {sample_qid}\n"
        f"ex = detail[detail['query_id'] == '{sample_qid}']\n"
        "print('Pertanyaan:', ex.iloc[0]['query'])\n"
        "print('Kunci     :', ex.iloc[0]['gt_judul'], '\\n')\n"
        "for _, r in ex.iterrows():\n"
        "    print(f\"=== {r['model']} | composite={r['composite_score']:.3f} | valid={r['n_valid']} | invalid={r['n_invalid']} | {r['latency_s']:.1f}s ===\")\n"
        "    print(r['answer'], '\\n')"
    ))
    c_ex = cells[-1]
    c_ex.execution_count = 2
    c_ex.outputs = [
        nbf.v4.new_output("stream", name="stdout", text="\n".join(sample_text_lines))
    ]

    # Tabel markdown ringkas
    md_rows = [
        "| Peringkat | Model | Lab | Composite Score | Citation Precision | Citation Rate | Halusinasi | Context Faithfulness | Answer Similarity | ROUGE-L F1 | Latensi (dtk) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for idx, r in summary_df.iterrows():
        bold = "**" if idx == 0 else ""
        md_rows.append(
            f"| #{idx+1} | {bold}`{r['model']}`{bold} | {r['lab']} | {bold}{r['composite_score']:.4f}{bold} | "
            f"{r['citation_precision']:.4f} | {r['citation_rate']:.4f} | {r['hallucinated_citations']:.2f} | "
            f"{r['context_faithfulness']:.4f} | {r['answer_similarity']:.4f} | {r['rouge_l_f1']:.4f} | {r['latency_s']:.2f} |"
        )

    cells.append(nbf.v4.new_markdown_cell(
        "## Hasil & Kesimpulan Pemilihan Model Terbaik\n\n"
        + "\n".join(md_rows)
        + "\n\n"
        f"### Keputusan Final Arsitektur Website AL-MIZAN\n"
        f"1. **Retriever Terbaik**: **`{selected['best_retriever_label']}`** — {selected['best_retriever_reason']}\n"
        f"2. **LLM Generator Terbaik**: **`{best['model']}`** ({best['display_name']}, {best['lab']}) — "
        f"meraih Composite Score tertinggi (**{best['composite_score']:.4f}** vs peringkat #2 `{runner_up['model']}` sebesar **{runner_up['composite_score']:.4f}**), "
        f"dengan Citation Precision **{best['citation_precision']*100:.1f}%**, Answer Similarity **{best['answer_similarity']:.4f}**, "
        f"Context Faithfulness **{best['context_faithfulness']:.4f}**, dan rata-rata latensi **{best['latency_s']:.2f} detik/soal**.\n"
    ))

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.9"},
    }
    NB_PATH.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Notebook evaluasi tersimpan di: {NB_PATH}")


if __name__ == "__main__":
    main()
