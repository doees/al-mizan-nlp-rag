"""Membangun dan MENJALANKAN (execute) keempat Jupyter Notebook resmi proyek AL-MIZAN v2
di folder `notebooks/` menggunakan interpreter Python 3.11 secara langsung sehingga setiap
sel memiliki `execution_count`, `stdout`, hasil tabel `DataFrame`, serta output gambar `image/png`
asli hasil eksekusi kode notebook, lalu menyimpan gambar hasil output sel ke `outputs/nb_*.png`
untuk disematkan langsung ke laporan final.

Notebook yang diperbarui & dijalankan:
1. notebooks/01_corpus_groundtruth.ipynb
2. notebooks/02_retrieval_rag.ipynb
3. notebooks/03_evaluasi_metode.ipynb
4. notebooks/04_evaluasi_llm.ipynb
"""

from __future__ import annotations

import base64
import io
import os
import sys
import traceback
from contextlib import redirect_stdout
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat as nbf
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
NB_DIR = ROOT / "notebooks"
OUT_DIR = ROOT / "outputs"
sys.path.insert(0, str(ROOT))


def execute_cells_inprocess(cells: list, workdir: Path) -> None:
    """Jalankan setiap code cell secara berurutan di Python 3.11 dan rekam stdout, repr akhir, dan plot matplotlib."""
    ns: dict = {"__name__": "__main__"}
    old_cwd = Path.cwd()
    os.chdir(workdir)
    exec_num = 1
    try:
        for cell in cells:
            if cell["cell_type"] != "code":
                continue
            code_str = cell["source"]
            cell["execution_count"] = exec_num
            cell["outputs"] = []

            plt.close("all")
            buf_out = io.StringIO()

            # Pisahkan ekspresi baris terakhir bila berdiri sendiri agar terevaluasi seperti Jupyter
            import ast
            tree = ast.parse(code_str, mode="exec")
            last_expr = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last_node = tree.body.pop()
                last_expr = ast.Expression(last_node.value)

            try:
                with redirect_stdout(buf_out):
                    if tree.body:
                        exec(compile(tree, "<notebook-cell>", "exec"), ns)
                    val = None
                    if last_expr is not None:
                        val = eval(compile(last_expr, "<notebook-cell>", "eval"), ns)
            except Exception:
                tb = traceback.format_exc()
                raise RuntimeError(f"Gagal mengeksekusi cell #{exec_num}:\n{code_str}\n\n{tb}")

            stdout_txt = buf_out.getvalue()
            if stdout_txt:
                cell["outputs"].append(nbf.v4.new_output("stream", name="stdout", text=stdout_txt))

            # Tangkap seluruh figure matplotlib yang masih terbuka sebagai display_data image/png
            for fnum in plt.get_fignums():
                fig = plt.figure(fnum)
                img_buf = io.BytesIO()
                fig.savefig(img_buf, format="png", dpi=220, bbox_inches="tight")
                b64 = base64.b64encode(img_buf.getvalue()).decode("ascii")
                cell["outputs"].append(
                    nbf.v4.new_output(
                        "display_data",
                        data={"image/png": b64, "text/plain": "<Figure matplotlib>"},
                        metadata={},
                    )
                )
            plt.close("all")

            if val is not None:
                data_bundle = {"text/plain": repr(val)}
                if isinstance(val, pd.DataFrame):
                    data_bundle["text/plain"] = val.to_string()
                    data_bundle["text/html"] = val.to_html()
                cell["outputs"].append(
                    nbf.v4.new_output("execute_result", execution_count=exec_num, data=data_bundle)
                )

            exec_num += 1
    finally:
        os.chdir(old_cwd)


def save_nb(path: Path, cells: list) -> None:
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3.11", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": sys.version.split()[0]},
    }
    execute_cells_inprocess(nb["cells"], path.parent)
    nbf.write(nb, str(path))
    print(f"[OK] Notebook selesai dieksekusi & disimpan: {path.relative_to(ROOT)} ({len(cells)} sel)")


def extract_cell_images_to_outputs(nb_path: Path, mapping: dict[int, str]) -> None:
    """Ambil byte PNG langsung dari output sel notebook yang sudah di-run."""
    nb = nbf.read(str(nb_path), as_version=4)
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for code_idx, out_filename in mapping.items():
        c = code_cells[code_idx]
        png_b64 = None
        for o in c.get("outputs", []):
            if "image/png" in o.get("data", {}):
                png_b64 = o["data"]["image/png"]
                break
        if not png_b64:
            raise RuntimeError(f"Tidak ditemukan image/png pada code cell index {code_idx} di {nb_path.name}")
        target = OUT_DIR / out_filename
        target.write_bytes(base64.b64decode(png_b64))
        print(f"     -> Ekstrak gambar output sel ke: outputs/{out_filename}")


# ==============================================================================
# NOTEBOOK 01: KORPUS BAHASA INDONESIA, GROUND TRUTH, & EDA
# ==============================================================================
def build_nb01() -> None:
    cells = [
        nbf.v4.new_markdown_cell(
            "# 01. Korpus Bahasa Indonesia, Ground Truth, dan Exploratory Data Analysis (EDA)\n\n"
            "Notebook ini memuat dan memeriksa ketiga korpus bersih Bahasa Indonesia beserta ground truth (`qrels`), "
            "serta menjalankan analisis eksplorasi data (EDA) dan dampak *preprocessing* Bahasa Indonesia (Sastrawi)."
        ),
        nbf.v4.new_code_cell(
            "import json\n"
            "import re\n"
            "import sys\n"
            "from collections import Counter\n"
            "from pathlib import Path\n\n"
            "import matplotlib.pyplot as plt\n"
            "import numpy as np\n"
            "import pandas as pd\n\n"
            "ROOT = Path('..').resolve()\n"
            "sys.path.insert(0, str(ROOT))\n"
            "DATA = ROOT / 'data'\n"
            "OUT  = ROOT / 'outputs'\n\n"
            "from islamqa_rag.data import load_corpora\n"
            "from islamqa_rag.retrievers import preprocess\n\n"
            "corpora = load_corpora()\n"
            "stats = json.loads((OUT / 'data_collection_stats.json').read_text(encoding='utf-8'))\n"
            "for nama, df in corpora.items():\n"
            "    print(f'{nama:<10}: {len(df):>6,} dokumen | kolom: {list(df.columns)}')"
        ),
        nbf.v4.new_markdown_cell("## 1. Rincian Jumlah Dokumen per Kategori pada Tiga Sumber Data"),
        nbf.v4.new_code_cell(
            "# Tabel distribusi 11 kategori utama + Lainnya pada IslamQA Bahasa Indonesia\n"
            "iq = corpora['islamqa']\n"
            "kat_df = iq['kategori'].value_counts().rename_axis('Kategori IslamQA ID').reset_index(name='Jumlah')\n"
            "kat_df['Proporsi (%)'] = (kat_df['Jumlah'] / len(iq) * 100).round(2)\n"
            "print(f'Total IslamQA ID bersih: {len(iq):,} dokumen (dari 5.970 URL sitemap; 2 difilter)')\n"
            "kat_df"
        ),
        nbf.v4.new_code_cell(
            "# Rincian Al-Qur'an Terjemahan Kemenag RI dan 5 Kitab Hadis Bahasa Indonesia\n"
            "qr = corpora['quran']\n"
            "rev_df = qr['revelation_type'].value_counts().rename_axis('Klasifikasi Surah').reset_index(name='Jumlah Ayat')\n"
            "rev_df['Proporsi (%)'] = (rev_df['Jumlah Ayat'] / len(qr) * 100).round(2)\n"
            "print('--- Al-Qur\\'an ID (Kemenag RI) ---')\n"
            "print(rev_df.to_string(index=False))\n\n"
            "bk_df = pd.DataFrame(stats['hadith']['book_breakdown'])[['book_name', 'raw_count', 'dropped_no_id', 'clean_count']]\n"
            "bk_df.columns = ['Kitab Hadis', 'Data Mentah', 'Difilter (Tanpa ID)', 'Hadis Bersih (ID)']\n"
            "print('\\n--- Hadis Bahasa Indonesia (5 Kitab) ---')\n"
            "bk_df"
        ),
        nbf.v4.new_code_cell(
            "# Ringkasan Ground Truth (Qrels)\n"
            "q_soal   = pd.read_csv(DATA / 'qrels_question.csv')\n"
            "q_quran  = pd.read_csv(DATA / 'qrels_quran.csv')\n"
            "q_hadith = pd.read_csv(DATA / 'qrels_hadith.csv')\n"
            "gt_df = pd.DataFrame([\n"
            "    {'Himpunan Uji': 'Soal Uji Tanya-Jawab (Asli + Parafrase)', 'Query Unik': len(q_soal), 'Pasangan Relevan': len(q_soal)},\n"
            "    {'Himpunan Uji': 'Sitasi Ayat Al-Qur\\'an pada IslamQA ID', 'Query Unik': q_quran['query_id'].nunique(), 'Pasangan Relevan': len(q_quran)},\n"
            "    {'Himpunan Uji': 'Sitasi Hadis Total pada IslamQA ID', 'Query Unik': q_hadith['query_id'].nunique(), 'Pasangan Relevan': len(q_hadith)},\n"
            "    {'Himpunan Uji': 'Sitasi Hadis Terverifikasi Sastrawi', 'Query Unik': q_hadith[q_hadith['terverifikasi']]['query_id'].nunique(), 'Pasangan Relevan': int(q_hadith['terverifikasi'].sum())},\n"
            "])\n"
            "gt_df"
        ),
        nbf.v4.new_markdown_cell("## 2. Visualisasi Komposisi Korpus dan Distribusi Kategori"),
        nbf.v4.new_code_cell(
            "# Plot 1: Ukuran tiap korpus bersih dan perbandingan hadis mentah vs bersih per kitab\n"
            "plt.rcParams.update({'font.size': 9.5})\n"
            "fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))\n\n"
            "names_c = ['IslamQA ID\\n(tanya-jawab)', 'Al-Qur\\'an ID\\n(ayat)', 'Hadis ID\\n(5 kitab)']\n"
            "vals_c = [len(corpora['islamqa']), len(corpora['quran']), len(corpora['hadith'])]\n"
            "bars = axes[0].bar(names_c, vals_c, color=['#3b5b7d', '#8c6d3f', '#4a7c59'], width=0.55)\n"
            "for b, v in zip(bars, vals_c):\n"
            "    axes[0].text(b.get_x() + b.get_width()/2, v + 450, f'{v:,}', ha='center', fontsize=9)\n"
            "axes[0].set_ylim(0, max(vals_c) * 1.14)\n"
            "axes[0].set_title('Ukuran tiap korpus bersih (total 36.525 dokumen)')\n"
            "axes[0].set_ylabel('Jumlah dokumen')\n"
            "axes[0].grid(axis='y', alpha=0.3)\n\n"
            "bk = pd.DataFrame(stats['hadith']['book_breakdown']).iloc[::-1]\n"
            "y_pos = np.arange(len(bk))\n"
            "axes[1].barh(y_pos + 0.17, bk['raw_count'], height=0.34, color='#b0b8c1', label='Mentah')\n"
            "axes[1].barh(y_pos - 0.17, bk['clean_count'], height=0.34, color='#4a7c59', label='Bersih (ID)')\n"
            "for i, (_, r) in enumerate(bk.iterrows()):\n"
            "    axes[1].text(r['clean_count'] + 110, i - 0.17, f\"{int(r['clean_count']):,}\", va='center', fontsize=8.5)\n"
            "axes[1].set_yticks(y_pos)\n"
            "axes[1].set_yticklabels(bk['book_key'])\n"
            "axes[1].set_xlim(0, bk['raw_count'].max() * 1.16)\n"
            "axes[1].set_title('Jumlah hadis per kitab (mentah vs bersih Bahasa Indonesia)')\n"
            "axes[1].legend(loc='lower right', frameon=True)\n"
            "axes[1].grid(axis='x', alpha=0.3)\n"
            "fig.tight_layout()"
        ),
        nbf.v4.new_code_cell(
            "# Plot 2: Distribusi kategori pada IslamQA Bahasa Indonesia\n"
            "kat_sorted = kat_df.iloc[::-1]\n"
            "fig, ax = plt.subplots(figsize=(9.5, 4.3))\n"
            "bars = ax.barh(kat_sorted['Kategori IslamQA ID'], kat_sorted['Jumlah'], color='#3b5b7d', height=0.68)\n"
            "for b, (_, r) in zip(bars, kat_sorted.iterrows()):\n"
            "    ax.text(r['Jumlah'] + 55, b.get_y() + b.get_height()/2, f\"{int(r['Jumlah']):,} ({r['Proporsi (%)']:.1f}%)\", va='center', fontsize=8.5)\n"
            "ax.set_xlim(0, kat_sorted['Jumlah'].max() * 1.24)\n"
            "ax.set_title('Distribusi kategori pada IslamQA Bahasa Indonesia (5.968 tanya-jawab)')\n"
            "ax.set_xlabel('Jumlah dokumen')\n"
            "ax.grid(axis='x', alpha=0.3)\n"
            "fig.tight_layout()"
        ),
        nbf.v4.new_markdown_cell("## 3. Analisis Dampak Preprocessing Bahasa Indonesia (Stopword & Sastrawi)"),
        nbf.v4.new_code_cell(
            "# Hitung 25 kata paling sering sebelum vs sesudah preprocessing Sastrawi pada IslamQA ID\n"
            "raw_counter = Counter()\n"
            "clean_counter = Counter()\n"
            "for txt in corpora['islamqa']['search_text']:\n"
            "    raw_toks = re.findall(r'[a-z0-9]+', str(txt).lower())\n"
            "    raw_counter.update(raw_toks)\n"
            "    clean_counter.update(preprocess(txt))\n\n"
            "fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0))\n"
            "top_raw = raw_counter.most_common(25)[::-1]\n"
            "top_cln = clean_counter.most_common(25)[::-1]\n"
            "axes[0].barh([w for w, _ in top_raw], [c for _, c in top_raw], color='#7f8c8d')\n"
            "axes[0].set_title('Mentah (tanpa buang stopword)')\n"
            "axes[0].set_xlabel('Frekuensi')\n"
            "axes[0].grid(axis='x', alpha=0.3)\n\n"
            "axes[1].barh([w for w, _ in top_cln], [c for _, c in top_cln], color='#3b5b7d')\n"
            "axes[1].set_title('Setelah preprocessing (stopword ID + Sastrawi)')\n"
            "axes[1].set_xlabel('Frekuensi')\n"
            "axes[1].grid(axis='x', alpha=0.3)\n"
            "fig.suptitle('25 kata paling sering pada IslamQA ID (judul + pertanyaan)', y=1.01)\n"
            "fig.tight_layout()"
        ),
        nbf.v4.new_code_cell(
            "# Rata-rata panjang token per dokumen & ukuran vocabulary sebelum vs sesudah preprocessing\n"
            "prep_rows = []\n"
            "for cname, label in [('islamqa', 'islamqa'), ('quran', 'quran'), ('hadith', 'hadith')]:\n"
            "    texts = corpora[cname]['search_text'].tolist()\n"
            "    raw_lists = [re.findall(r'[a-z0-9]+', str(t).lower()) for t in texts]\n"
            "    cln_lists = [preprocess(t) for t in texts]\n"
            "    raw_vocab = len({w for lst in raw_lists for w in lst})\n"
            "    cln_vocab = len({w for lst in cln_lists for w in lst})\n"
            "    prep_rows.append({\n"
            "        'Korpus': label,\n"
            "        'Mean Token Mentah': round(float(np.mean([len(x) for x in raw_lists])), 2),\n"
            "        'Mean Token Bersih': round(float(np.mean([len(x) for x in cln_lists])), 2),\n"
            "        'Reduksi Token (%)': round((1 - np.mean([len(x) for x in cln_lists]) / np.mean([len(x) for x in raw_lists])) * 100, 1),\n"
            "        'Vocab Mentah': raw_vocab,\n"
            "        'Vocab Bersih': cln_vocab,\n"
            "        'Reduksi Vocab (%)': round((1 - cln_vocab / raw_vocab) * 100, 1),\n"
            "    })\n"
            "prep_df = pd.DataFrame(prep_rows)\n"
            "print(prep_df.to_string(index=False))\n\n"
            "fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))\n"
            "x = np.arange(len(prep_df))\n"
            "w = 0.36\n"
            "axes[0].bar(x - w/2, prep_df['Mean Token Mentah'], w, color='#8d99ae', label='mentah')\n"
            "axes[0].bar(x + w/2, prep_df['Mean Token Bersih'], w, color='#3b5b7d', label='akhir (Sastrawi)')\n"
            "axes[0].set_xticks(x)\n"
            "axes[0].set_xticklabels(prep_df['Korpus'])\n"
            "axes[0].set_title('Rata-rata token per dokumen')\n"
            "axes[0].legend()\n"
            "axes[0].grid(axis='y', alpha=0.3)\n\n"
            "axes[1].bar(x - w/2, prep_df['Vocab Mentah'], w, color='#8d99ae', label='mentah')\n"
            "axes[1].bar(x + w/2, prep_df['Vocab Bersih'], w, color='#4a7c59', label='akhir (Sastrawi)')\n"
            "axes[1].set_xticks(x)\n"
            "axes[1].set_xticklabels(prep_df['Korpus'])\n"
            "axes[1].set_title('Ukuran vocabulary (kata unik)')\n"
            "axes[1].legend()\n"
            "axes[1].grid(axis='y', alpha=0.3)\n"
            "fig.tight_layout()"
        ),
    ]
    nb_path = NB_DIR / "01_corpus_groundtruth.ipynb"
    save_nb(nb_path, cells)
    extract_cell_images_to_outputs(
        nb_path,
        {
            4: "nb01_komposisi_korpus.png",
            5: "nb01_distribusi_kategori_islamqa.png",
            6: "nb01_top25_kata_preprocessing.png",
            7: "nb01_panjang_kata_kosakata.png",
        },
    )


# ==============================================================================
# NOTEBOOK 02: PIPELINE RETRIEVAL NOMIC-V2 & GENERASI JAWABAN RAG GEMMA 3 4B
# ==============================================================================
def build_nb02() -> None:
    cells = [
        nbf.v4.new_markdown_cell(
            "# 02. Pipeline Retrieval (`Nomic-Embed-v2-MoE`) dan RAG (`Gemma 3 4B`)\n\n"
            "Notebook ini menguji eksekusi langsung sistem pencarian multi-korpus dan generasi jawaban RAG "
            "berbahasa Indonesia beserta pemeriksaan validitas sitasi `[ID]` pada sampel kueri uji."
        ),
        nbf.v4.new_code_cell(
            "import sys\n"
            "import time\n"
            "from pathlib import Path\n"
            "import pandas as pd\n\n"
            "ROOT = Path('..').resolve()\n"
            "sys.path.insert(0, str(ROOT))\n\n"
            "from islamqa_rag.config import BEST_RETRIEVER, DEFAULT_LLM\n"
            "from islamqa_rag.pipeline import IslamQAChatbot\n"
            "from islamqa_rag.generator import generate_web_answer, check_citations, strip_thinking\n\n"
            "bot = IslamQAChatbot(method=BEST_RETRIEVER)\n"
            "print('Active Retriever :', bot.method)\n"
            "print('Default Generator:', DEFAULT_LLM)"
        ),
        nbf.v4.new_code_cell(
            "# Uji penelusuran pada soal uji parafrase P04\n"
            "query = 'Bagaimana cara mengganti utang ibadah wajib yang terlewat di masa lalu apabila lupa jumlah pastinya?'\n"
            "t0 = time.perf_counter()\n"
            "q_res = bot.retrieve_questions(query, k=5)\n"
            "dalil = bot.retrieve_dalil(query, k_quran=5, k_hadith=5)\n"
            "dt_ms = (time.perf_counter() - t0) * 1000\n"
            "print(f'Query: {query}')\n"
            "print(f'Waktu retrieval 3 korpus: {dt_ms:.1f} ms\\n')\n"
            "pd.DataFrame([{\n"
            "    'Rank': i + 1,\n"
            "    'ID': f\"QA-{r['doc_id']}\",\n"
            "    'Skor': round(r['score'], 4),\n"
            "    'Kategori': r['kategori'],\n"
            "    'Judul Artikel': r['judul'][:85],\n"
            "} for i, r in enumerate(q_res['islamqa'])])"
        ),
        nbf.v4.new_code_cell(
            "# Tampilkan Top-3 Ayat Al-Qur'an dan Top-3 Hadis yang ditemukan\n"
            "rows_dalil = []\n"
            "for r in dalil['quran'][:3]:\n"
            "    rows_dalil.append({'Jenis': 'Al-Qur\\'an', 'ID': f\"QS {r['doc_id']}\", 'Skor': round(r['score'], 4), 'Teks Terjemahan': r['text_id'][:110]})\n"
            "for r in dalil['hadith'][:3]:\n"
            "    rows_dalil.append({'Jenis': 'Hadis', 'ID': r['doc_id'], 'Skor': round(r['score'], 4), 'Teks Terjemahan': r['text_id'][:110]})\n"
            "pd.DataFrame(rows_dalil)"
        ),
        nbf.v4.new_code_cell(
            "# Uji generasi jawaban RAG menggunakan Gemma 3 4B & verifikasi sitasi\n"
            "bundle = {'islamqa': q_res['islamqa'], 'quran': dalil['quran'], 'hadith': dalil['hadith']}\n"
            "sources = bot.sources_for_llm(bundle, n=3)\n"
            "source_ids = [sid for sid, _ in sources]\n"
            "t0 = time.perf_counter()\n"
            "raw_ans = generate_web_answer(query, sources, model='gemma3:4b', lang='id', stream=False)\n"
            "ans = strip_thinking(raw_ans)\n"
            "valid_c, invalid_c = check_citations(ans, source_ids)\n"
            "print(f'Konteks tersedia : {source_ids}')\n"
            "print(f'Waktu generasi   : {time.perf_counter() - t0:.2f} detik')\n"
            "print(f'Sitasi valid     : {valid_c}')\n"
            "print(f'Sitasi halusinasi: {invalid_c}\\n')\n"
            "print(ans)"
        ),
    ]
    save_nb(NB_DIR / "02_retrieval_rag.ipynb", cells)


# ==============================================================================
# NOTEBOOK 03: EVALUASI 12 METODE RETRIEVAL, CONTOH BENAR/SALAH, & IMPROVING
# ==============================================================================
def build_nb03() -> None:
    cells = [
        nbf.v4.new_markdown_cell(
            "# 03. Evaluasi Perbandingan 12 Metode Retrieval dan Analisis Improving\n\n"
            "Notebook ini menyajikan hasil evaluasi kuantitatif 12 metode retrieval (4 kategori × 3 metode) "
            "pada tiga dataset Bahasa Indonesia (`IslamQA ID`, `Al-Qur'an ID`, dan `Hadis ID`), pemeriksaan "
            "contoh hasil pencarian Benar dan Salah, serta hasil ablasi *Improving* Multi-View Ensemble (`MV1`–`MV3`)."
        ),
        nbf.v4.new_code_cell(
            "import json\n"
            "from pathlib import Path\n"
            "import matplotlib.pyplot as plt\n"
            "import numpy as np\n"
            "import pandas as pd\n\n"
            "ROOT = Path('..').resolve()\n"
            "OUT  = ROOT / 'outputs'\n\n"
            "ret_df  = pd.read_csv(OUT / 'eval_retrieval_metode.csv')\n"
            "long_df = pd.read_csv(OUT / 'eval_retrieval_per_dataset.csv')\n"
            "ab_df   = pd.read_csv(OUT / 'eval_improving_ablation.csv')\n"
            "ex_json = json.loads((OUT / 'eval_retrieval_examples.json').read_text(encoding='utf-8'))\n\n"
            "# Tabel Comparison Method (Macro Average 3 Dataset pada K = 5 & Ranking @10)\n"
            "comp_tbl = pd.DataFrame({\n"
            "    'No': range(1, len(ret_df) + 1),\n"
            "    'Method': ret_df['label'],\n"
            "    'Kategori': ret_df['kategori'],\n"
            "    'P': ret_df['macro_p5'].round(4),\n"
            "    'R': ret_df['macro_r5'].round(4),\n"
            "    'F1-Score': ret_df['macro_f1_5'].round(4),\n"
            "    'MRR@10': ret_df['macro_mrr10'].round(4),\n"
            "    'nDCG@10': ret_df['macro_ndcg10'].round(4),\n"
            "    'R@10': ret_df['macro_r10'].round(4),\n"
            "    'Composite': ret_df['macro_composite'].round(4),\n"
            "    'Latency (ms)': ret_df['avg_latency_ms'].round(1),\n"
            "})\n"
            "comp_tbl"
        ),
        nbf.v4.new_code_cell(
            "# Rincian F1-Score@5 dan MRR@10 pada masing-masing dataset Bahasa Indonesia\n"
            "piv_f1  = long_df.pivot(index='method', columns='dataset', values='f1_5').loc[ret_df['method']]\n"
            "piv_mrr = long_df.pivot(index='method', columns='dataset', values='mrr_10').loc[ret_df['method']]\n"
            "ds_tbl = pd.DataFrame({\n"
            "    'Method': ret_df['label'].values,\n"
            "    'Asli F1@5': piv_f1['islamqa_asli'].round(4).values,\n"
            "    'Asli MRR@10': piv_mrr['islamqa_asli'].round(4).values,\n"
            "    'Para F1@5': piv_f1['islamqa_parafrase'].round(4).values,\n"
            "    'Para MRR@10': piv_mrr['islamqa_parafrase'].round(4).values,\n"
            "    'Quran F1@5': piv_f1['quran'].round(4).values,\n"
            "    'Quran MRR@10': piv_mrr['quran'].round(4).values,\n"
            "    'Hadis F1@5': piv_f1['hadith'].round(4).values,\n"
            "    'Hadis MRR@10': piv_mrr['hadith'].round(4).values,\n"
            "})\n"
            "ds_tbl"
        ),
        nbf.v4.new_code_cell(
            "# Plot perbandingan 12 metode retrieval (F1-Score@5 & MRR@10 Macro serta MRR@10 per Dataset)\n"
            "plt.rcParams.update({'font.size': 9.0})\n"
            "fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), gridspec_kw={'width_ratios': [1.15, 1.0]})\n\n"
            "df_plot = ret_df.iloc[::-1]\n"
            "y = np.arange(len(df_plot))\n"
            "short_lbl = [l.replace(' (mmarco-MiniLM / nomic_v2)', '').replace(' (BM25 + Nomic-Embed-v2-MoE)', '').replace(' (0.1, 0.2, 0.7)', '') for l in df_plot['label']]\n"
            "axes[0].barh(y + 0.18, df_plot['macro_mrr10'], height=0.35, color='#3b5b7d', label='Macro MRR@10')\n"
            "axes[0].barh(y - 0.18, df_plot['macro_f1_5'], height=0.35, color='#8c6d3f', label='Macro F1-Score (K=5)')\n"
            "for i, (_, r) in enumerate(df_plot.iterrows()):\n"
            "    axes[0].text(r['macro_mrr10'] + 0.006, i + 0.18, f\"{r['macro_mrr10']:.3f}\", va='center', fontsize=8)\n"
            "axes[0].set_yticks(y)\n"
            "axes[0].set_yticklabels(short_lbl)\n"
            "axes[0].set_xlim(0, 0.42)\n"
            "axes[0].set_xlabel('Skor rata-rata makro 3 dataset')\n"
            "axes[0].set_title('Perbandingan 12 Metode Retrieval (Macro)')\n"
            "axes[0].legend(loc='lower right')\n"
            "axes[0].grid(axis='x', alpha=0.3)\n\n"
            "ds_cols = ['islamqa_asli', 'islamqa_parafrase', 'quran', 'hadith']\n"
            "ds_names = ['QA Asli', 'QA Parafrase', 'Al-Qur\\'an', 'Hadis']\n"
            "mat = piv_mrr[ds_cols].values\n"
            "im = axes[1].imshow(mat, cmap='Greys', aspect='auto', vmin=0.0, vmax=1.05)\n"
            "axes[1].set_xticks(np.arange(len(ds_names)))\n"
            "axes[1].set_xticklabels(ds_names)\n"
            "axes[1].set_yticks(np.arange(len(ret_df)))\n"
            "axes[1].set_yticklabels([l.replace(' (mmarco-MiniLM / nomic_v2)', '').replace(' (BM25 + Nomic-Embed-v2-MoE)', '').replace(' (0.1, 0.2, 0.7)', '') for l in ret_df['label']])\n"
            "for i in range(mat.shape[0]):\n"
            "    for j in range(mat.shape[1]):\n"
            "        col_t = 'white' if mat[i, j] > 0.55 else 'black'\n"
            "        axes[1].text(j, i, f'{mat[i, j]:.3f}', ha='center', va='center', color=col_t, fontsize=8)\n"
            "axes[1].set_title('MRR@10 per Dataset Bahasa Indonesia')\n"
            "fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)\n"
            "fig.tight_layout()"
        ),
        nbf.v4.new_code_cell(
            "# Contoh Hasil Pencarian Benar dan Salah (ID Ground Truth vs Top-3 Dikembalikan)\n"
            "picks = [\n"
            "    ('IslamQA', 'islamqa_parafrase', 'P04'), ('IslamQA', 'islamqa_parafrase', 'P14'),\n"
            "    ('IslamQA', 'islamqa_parafrase', 'P01'), ('IslamQA', 'islamqa_parafrase', 'P10'),\n"
            "    ('Al-Qur\\'an', 'quran', '390'), ('Al-Qur\\'an', 'quran', '5538'),\n"
            "    ('Al-Qur\\'an', 'quran', '1050'), ('Al-Qur\\'an', 'quran', '1245'),\n"
            "    ('Hadis', 'hadith', '132420'), ('Hadis', 'hadith', '140208'),\n"
            "    ('Hadis', 'hadith', '251'), ('Hadis', 'hadith', '329'),\n"
            "]\n"
            "ex_rows = []\n"
            "for ds_lbl, ds_k, qid in picks:\n"
            "    it = next(x for x in ex_json['examples'][ds_k] if str(x['query_id']) == qid)\n"
            "    rk = it['methods']['nomic_v2']['hit_rank']\n"
            "    ex_rows.append({\n"
            "        'Dataset': ds_lbl,\n"
            "        'Query ID': qid,\n"
            "        'Query': it['query_text'][:55],\n"
            "        'Ground Truth': ', '.join(it['ground_truth_ids'][:2]),\n"
            "        'BM25 Top-3': ', '.join(it['methods']['bm25']['top5_ids'][:3]),\n"
            "        'Nomic-v2 Top-3': ', '.join(it['methods']['nomic_v2']['top5_ids'][:3]),\n"
            "        'Status Nomic': f'Benar (Rank {rk})' if (rk and rk <= 5) else 'Salah (>5)',\n"
            "    })\n"
            "pd.DataFrame(ex_rows)"
        ),
        nbf.v4.new_code_cell(
            "# Tabel & Grafik Ablasi Improving (Leksikal -> Hybrid RRF -> Weighted 3-Way -> Multi-View Ensemble)\n"
            "print(ab_df.round(4).to_string(index=False))\n\n"
            "sel_cfg = [\n"
            "    'BM25+ (Baseline Leksikal)',\n"
            "    'Hybrid RRF Setara (BM25+nomic_v2)',\n"
            "    'Weighted 3-Way W2 (0.10, 0.20, 0.70)',\n"
            "    'Cross-Encoder Rerank (nomic_v2)',\n"
            "    'MV1 (0.45 Nomic + 0.45 BGE-M3 + 0.10 BM25+)',\n"
            "    'MV3 (0.50 Nomic + 0.50 BGE-M3)',\n"
            "]\n"
            "sub_ab = ab_df[ab_df['config'].isin(sel_cfg)].copy()\n"
            "short_c = ['BM25+\\n(Baseline)', 'Hybrid RRF\\n(Setara)', 'Weighted\\n3-Way (W2)', 'Cross-Encoder\\nRerank', 'Multi-View\\nMV1', 'Multi-View\\nMV3']\n\n"
            "fig, ax = plt.subplots(figsize=(9.8, 4.0))\n"
            "x = np.arange(len(sub_ab))\n"
            "w = 0.25\n"
            "ax.bar(x - w, sub_ab['macro_f1_5'], w, color='#8d99ae', label='Macro F1-Score (K=5)')\n"
            "ax.bar(x, sub_ab['macro_mrr10'], w, color='#3b5b7d', label='Macro MRR@10')\n"
            "ax.bar(x + w, sub_ab['macro_composite'], w, color='#4a7c59', label='Macro Composite')\n"
            "for i, (_, r) in enumerate(sub_ab.iterrows()):\n"
            "    ax.text(i + w, r['macro_composite'] + 0.008, f\"{r['macro_composite']:.3f}\", ha='center', fontsize=8)\n"
            "ax.set_xticks(x)\n"
            "ax.set_xticklabels(short_c)\n"
            "ax.set_ylim(0, 0.44)\n"
            "ax.set_ylabel('Skor rata-rata makro')\n"
            "ax.set_title('Hasil Ablasi Improving Retrieval pada 3 Dataset Bahasa Indonesia')\n"
            "ax.legend(loc='upper left')\n"
            "ax.grid(axis='y', alpha=0.3)\n"
            "fig.tight_layout()"
        ),
    ]
    nb_path = NB_DIR / "03_evaluasi_metode.ipynb"
    save_nb(nb_path, cells)
    extract_cell_images_to_outputs(
        nb_path,
        {
            2: "nb03_perbandingan_12metode.png",
            4: "nb03_ablasi_improving.png",
        },
    )


# ==============================================================================
# NOTEBOOK 04: EVALUASI 5 MODEL LLM LOKAL PADA 30 SOAL PARAFRASE INDONESIA
# ==============================================================================
def build_nb04() -> None:
    cells = [
        nbf.v4.new_markdown_cell(
            "# 04. Evaluasi Perbandingan 5 Model LLM Lokal pada 30 Soal Parafrase Bahasa Indonesia\n\n"
            "Notebook ini mengevaluasi keluaran generasi jawaban RAG dari **5 model LLM lokal (Ollama)** "
            "pada **30 soal uji parafrase Bahasa Indonesia (`P01`–`P30`)** menggunakan konteks identik Top-3 "
            "hasil retriever `Nomic-Embed-v2-MoE`."
        ),
        nbf.v4.new_code_cell(
            "from pathlib import Path\n"
            "import matplotlib.pyplot as plt\n"
            "import numpy as np\n"
            "import pandas as pd\n\n"
            "ROOT = Path('..').resolve()\n"
            "OUT  = ROOT / 'outputs'\n\n"
            "llm_df = pd.read_csv(OUT / 'eval_llm_metode.csv')\n"
            "detail = pd.read_csv(OUT / 'eval_llm_detail.csv')\n"
            "print(f'Total baris evaluasi detail: {len(detail)} ({detail[\"model\"].nunique()} model x {detail[\"query_id\"].nunique()} soal parafrase)')\n"
            "llm_df[['display_name', 'lab', 'citation_precision', 'citation_rate', 'hallucinated_citations', 'context_faithfulness', 'answer_similarity', 'rouge_l_f1', 'latency_s', 'composite_score']].round(4)"
        ),
        nbf.v4.new_code_cell(
            "# Plot perbandingan metrik utama dan latensi 5 model LLM lokal\n"
            "plt.rcParams.update({'font.size': 9.0})\n"
            "fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0))\n\n"
            "x = np.arange(len(llm_df))\n"
            "w = 0.25\n"
            "short_m = [m.replace(' Instruct', '') for m in llm_df['display_name']]\n"
            "axes[0].bar(x - w, llm_df['citation_precision'], w, color='#3b5b7d', label='Citation Precision')\n"
            "axes[0].bar(x, llm_df['context_faithfulness'], w, color='#8d99ae', label='Context Faithfulness')\n"
            "axes[0].bar(x + w, llm_df['composite_score'], w, color='#4a7c59', label='Composite Score')\n"
            "axes[0].set_xticks(x)\n"
            "axes[0].set_xticklabels(short_m, rotation=15, ha='right')\n"
            "axes[0].set_ylim(0, 1.08)\n"
            "axes[0].set_ylabel('Skor (0 - 1)')\n"
            "axes[0].set_title('Perbandingan Metrik Kualitas 5 Model LLM')\n"
            "axes[0].legend(loc='lower left', fontsize=8)\n"
            "axes[0].grid(axis='y', alpha=0.3)\n\n"
            "rev = llm_df.iloc[::-1]\n"
            "y = np.arange(len(rev))\n"
            "bars = axes[1].barh(y, rev['composite_score'], color='#3b5b7d', height=0.55)\n"
            "for b, (_, r) in zip(bars, rev.iterrows()):\n"
            "    axes[1].text(r['composite_score'] + 0.015, b.get_y() + b.get_height()/2, f\"{r['composite_score']:.4f} ({r['latency_s']:.1f}s)\", va='center', fontsize=8.5)\n"
            "axes[1].set_yticks(y)\n"
            "axes[1].set_yticklabels([m.replace(' Instruct', '') for m in rev['display_name']])\n"
            "axes[1].set_xlim(0, 0.92)\n"
            "axes[1].set_xlabel('Composite Score (beserta rata-rata latensi)')\n"
            "axes[1].set_title('Peringkat Akhir Model Generator RAG')\n"
            "axes[1].grid(axis='x', alpha=0.3)\n"
            "fig.tight_layout()"
        ),
        nbf.v4.new_code_cell(
            "# Contoh perbandingan keluaran jawaban ke-5 model LLM pada soal parafrase P04\n"
            "ex = detail[detail['query_id'] == 'P04']\n"
            "print('Query ID  :', ex.iloc[0]['query_id'])\n"
            "print('Pertanyaan:', ex.iloc[0]['query'])\n"
            "print('GT Artikel: QA-' + str(ex.iloc[0]['gt_doc_id']), '-', ex.iloc[0]['gt_judul'], '\\n')\n"
            "for _, r in ex.iterrows():\n"
            "    print(f\"=== {r['model']} | composite={r['composite_score']:.3f} | valid={r['n_valid']} | invalid={r['n_invalid']} | {r['latency_s']:.1f}s ===\")\n"
            "    print(str(r['answer'])[:360].strip(), '...\\n')"
        ),
    ]
    nb_path = NB_DIR / "04_evaluasi_llm.ipynb"
    save_nb(nb_path, cells)
    extract_cell_images_to_outputs(nb_path, {1: "nb04_evaluasi_5llm.png"})


def main() -> None:
    build_nb01()
    build_nb02()
    build_nb03()
    build_nb04()
    print("\n[SELESAI] Seluruh 4 notebook proyek berhasil dijalankan & gambar output sel tersimpan.")


if __name__ == "__main__":
    main()
