"""Menyusun Laporan Final (.docx) AL-MIZAN v2 yang memenuhi seluruh catatan revisi dosen:
- Judul langsung menyebut metode terbaik (tanpa kata 'Perbandingan')
- Format author 1 kalimat Nama (NIM) + baris email terpisah
- Seluruh pernyataan urgensi & pemilihan metode berreferensi ilmiah valid
- Tabel jumlah dokumen per kategori untuk IslamQA ID, Al-Qur'an ID, dan Hadis ID (100% Bahasa Indonesia)
- Flowchart mulai dari pengumpulan data (outputs/flowchart_metodologi_v2.png)
- Hasil: 12 metode retrieval (4 kategori x 3 metode) pada 3 dataset + insight tiap dataset +
  contoh hasil benar/salah lengkap dengan ID ground truth & ID hasil di subbab retrieval (tanpa subbab error analysis terpisah)
- Diskusi berbasis fakta eksperimen + subbab Improving Multi-View Ensemble
- Gaya bahasa mahasiswa yang lugas dan natural

Output: Laporan/Laporan Final FP NLP Group E.docx
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import docx
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"
LAPORAN_DIR = ROOT / "Laporan"
OUT_DOCX = LAPORAN_DIR / "Laporan Final FP NLP Group E.docx"

FONT_NAME = "Times New Roman"


def set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=60, bottom=60, left=90, right=90) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color="CBD5E1") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="0F766E"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="0F766E"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def prevent_row_split(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def repeat_header_row(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))


def add_run(p, text: str, bold=False, italic=False, size=11, color=(15, 23, 42)):
    r = p.add_run(text)
    r.font.name = FONT_NAME
    r.font.size = Pt(size)
    r.bold = bold
    r.italic = italic
    r.font.color.rgb = RGBColor(*color)
    return r


def add_para(doc, text: str = "", bold=False, italic=False, size=11, align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=6, space_before=0, line_spacing=1.25):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = line_spacing
    if text:
        add_run(p, text, bold=bold, italic=italic, size=size)
    return p


def add_heading_1(doc, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    add_run(p, text, bold=True, size=13, color=(7, 56, 46))
    # Add bottom subtle border under H1
    pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="3" w:color="0F766E"/></w:pBdr>')
    p._p.get_or_add_pPr().append(pBdr)
    return p


def add_heading_2(doc, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    add_run(p, text, bold=True, size=11.5, color=(15, 23, 42))
    return p


def add_figure(doc, img_path: Path, caption: str, width_in: float = 6.5):
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    add_run(p_cap, caption, italic=True, size=9.5, color=(71, 85, 105))


def add_styled_table(
    doc,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float] | None = None,
    right_align_cols: set[int] | None = None,
    highlight_rows: set[int] | None = None,
    font_size: float = 9.0,
):
    right_align_cols = right_align_cols or set()
    highlight_rows = highlight_rows or set()
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)

    # Header
    hdr_row = table.rows[0]
    repeat_header_row(hdr_row)
    prevent_row_split(hdr_row)
    for c_i, h_text in enumerate(headers):
        cell = hdr_row.cells[c_i]
        set_cell_shading(cell, "0B3B2E")
        set_cell_margins(cell, top=70, bottom=70, left=75, right=75)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        if col_widths:
            cell.width = Inches(col_widths[c_i])
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if c_i in right_align_cols else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.space_before = Pt(0)
        add_run(p, h_text, bold=True, size=font_size, color=(255, 255, 255))

    # Data rows
    for r_i, row_vals in enumerate(rows):
        row = table.rows[r_i + 1]
        prevent_row_split(row)
        is_hl = r_i in highlight_rows
        bg = "DCFCE7" if is_hl else ("F8FAFC" if r_i % 2 == 1 else "FFFFFF")
        for c_i, val in enumerate(row_vals):
            cell = row.cells[c_i]
            set_cell_shading(cell, bg)
            set_cell_margins(cell, top=55, bottom=55, left=75, right=75)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if col_widths:
                cell.width = Inches(col_widths[c_i])
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if c_i in right_align_cols else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.space_before = Pt(0)
            add_run(p, str(val), bold=is_hl, size=font_size, color=(15, 23, 42))

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(6)
    return table


def add_table_caption(doc, caption: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    add_run(p, caption, bold=True, size=9.5, color=(15, 23, 42))


def fmt_id(val: float, decimals: int = 4) -> str:
    return f"{val:.{decimals}f}".replace(".", ",")


def fmt_int_id(val: int) -> str:
    return f"{val:,}".replace(",", ".")


def add_page_number_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_run(p, "AL-MIZAN v2 — Kelompok E (NLP FTMM UNAIR)   |   Halaman ", size=8.5, color=(100, 116, 139))
    fldSimple = OxmlElement("w:fldSimple")
    fldSimple.set(qn("w:instr"), "PAGE")
    p._p.append(fldSimple)


def main() -> None:
    LAPORAN_DIR.mkdir(parents=True, exist_ok=True)
    stats = json.loads((OUTPUTS_DIR / "data_collection_stats.json").read_text(encoding="utf-8"))
    ret_df = pd.read_csv(OUTPUTS_DIR / "eval_retrieval_metode.csv")
    ab_df = pd.read_csv(OUTPUTS_DIR / "eval_improving_ablation.csv")
    llm_df = pd.read_csv(OUTPUTS_DIR / "eval_llm_metode.csv")
    ex_data = json.loads((OUTPUTS_DIR / "eval_retrieval_examples.json").read_text(encoding="utf-8"))

    doc = docx.Document()
    sec = doc.sections[0]
    sec.page_width = Inches(8.27)   # A4 width
    sec.page_height = Inches(11.69) # A4 height
    sec.top_margin = Inches(0.85)
    sec.bottom_margin = Inches(0.80)
    sec.left_margin = Inches(0.90)
    sec.right_margin = Inches(0.90)
    add_page_number_footer(sec)

    # Set default Normal style font
    normal_style = doc.styles["Normal"]
    normal_style.font.name = FONT_NAME
    normal_style.font.size = Pt(11)

    # ------------------------------------------------------------ JUDUL & PENULIS
    p_title = add_para(
        doc,
        "SISTEM PENCARIAN INFORMASI PENGETAHUAN ISLAMI BERBASIS RETRIEVAL-AUGMENTED GENERATION "
        "MENGGUNAKAN METODE NOMIC-EMBED-TEXT-V2-MOE",
        bold=True,
        size=14,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after=8,
        line_spacing=1.2,
    )
    p_title.runs[0].font.color.rgb = RGBColor(7, 40, 34)

    # Catatan dosen: author hanya nama (nim) dalam satu kalimat, lalu email dipisah
    add_para(
        doc,
        "Muhammad Firdaus (164241030), Mahad Madani Rafan (164241065), Jessica Mercy Assa (164241036), "
        "Mirza Nabila Ramadhani Handoko (164241013), dan Muhammad Nauval Martha Aryasetya (164231064)",
        bold=True,
        size=10.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after=2,
        line_spacing=1.15,
    )
    add_para(
        doc,
        "Program Studi Teknologi Sains Data, Fakultas Teknologi Maju dan Multidisiplin, Universitas Airlangga",
        italic=True,
        size=10,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after=2,
        line_spacing=1.15,
    )
    add_para(
        doc,
        "Email: muhammad.firdaus-2024@ftmm.unair.ac.id, mahad.madani.rafan-2024@ftmm.unair.ac.id, "
        "jessica.mercy.assa-2024@ftmm.unair.ac.id, mirza.nabila.ramadhani-2024@ftmm.unair.ac.id, "
        "muhammad.nauval.martha2023@ftmm.unair.ac.id",
        size=9.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after=12,
        line_spacing=1.15,
    )

    # ------------------------------------------------------------ ABSTRAK
    add_heading_1(doc, "ABSTRAK")
    p_abs = add_para(doc, size=10.5, space_after=4, line_spacing=1.2)
    add_run(p_abs, "Latar Belakang: ", bold=True, size=10.5)
    add_run(
        p_abs,
        "Masyarakat muslim sering kesulitan mencari rujukan keislaman secara daring karena kata pertanyaan sehari-hari "
        "kerap berbeda dengan istilah baku pada Al-Qur'an, hadis, maupun fatwa ulama (Bashir et al., 2023; Malhas et al., 2022). "
        "Di sisi lain, penggunaan model bahasa besar secara langsung tanpa rujukan berisiko menimbulkan halusinasi pada topik agama yang sensitif (Atif et al., 2025). ",
        size=10.5,
    )
    p_abs2 = add_para(doc, size=10.5, space_after=4, line_spacing=1.2)
    add_run(p_abs2, "Metode: ", bold=True, size=10.5)
    add_run(
        p_abs2,
        "Kami membangun sistem AL-MIZAN menggunakan korpus penuh berbahasa Indonesia berjumlah 36.525 dokumen "
        "(5.968 tanya-jawab islamqa.info/id, 6.236 ayat Al-Qur'an terjemahan Kemenag RI, dan 24.321 hadis bersih dari lima kitab). "
        "Sebanyak 12 metode pencarian informasi dari empat kategori (leksikal, distributional dan neural sparse, dense bi-encoder, serta hybrid/reranking) "
        "diuji terpisah pada ketiga dataset, dilanjutkan pengujian lima model Large Language Model (LLM) lokal pada 30 soal parafrase berbahasa Indonesia. ",
        size=10.5,
    )
    p_abs3 = add_para(doc, size=10.5, space_after=6, line_spacing=1.2)
    add_run(p_abs3, "Hasil: ", bold=True, size=10.5)
    add_run(
        p_abs3,
        "Model Nomic-Embed-v2-MoE meraih peringkat pertama di antara 12 metode tunggal dengan Macro Composite 0,3543, "
        "MRR@10 soal asli 1,0000, MRR@10 parafrase 0,5006, dan MRR@10 Al-Qur'an tertinggi sebesar 0,2007 (latensi rata-rata 35,3 ms). "
        "Eksperimen perbaikan (improving) berbasis Multi-View Ensemble (0,45 Nomic-v2 + 0,45 BGE-M3 + 0,10 BM25+) mampu menaikkan "
        "Macro Composite ke 0,3817 dan MRR@10 hadis dari 0,0599 menjadi 0,0817. Pada tahap generasi jawaban, Gemma 3 4B menjadi LLM terbaik "
        "(Composite 0,7299; presisi sitasi 95,99%; 100% jawaban menyertakan sitasi valid). ",
        size=10.5,
    )
    p_kw = add_para(doc, size=10, space_after=10)
    add_run(p_kw, "Kata Kunci: ", bold=True, italic=True, size=10)
    add_run(
        p_kw,
        "Information Retrieval, Retrieval-Augmented Generation, Nomic-Embed-v2-MoE, Multi-View Ensemble, Teks Keislaman Bahasa Indonesia",
        italic=True,
        size=10,
    )

    # ------------------------------------------------------------ BAB 1 PENDAHULUAN
    add_heading_1(doc, "1. PENDAHULUAN")
    add_para(
        doc,
        "Kebutuhan masyarakat untuk mengakses rujukan hukum dan pengetahuan Islam secara cepat semakin meningkat seiring "
        "berkembangnya portal tanya-jawab fatwa, Al-Qur'an digital, dan koleksi hadis daring (Bashir et al., 2023). "
        "Meskipun data tersebut tersedia secara terbuka, pencarian berbasis kata kunci biasa sering gagal menemukan dokumen "
        "yang relevan karena adanya kesenjangan kosakata (vocabulary mismatch). Pertanyaan masyarakat awam umumnya memakai "
        "ungkapan sehari-hari, sedangkan ayat Al-Qur'an, terjemahan hadis, maupun penjelasan fatwa sering menggunakan istilah "
        "fikih yang spesifik atau kalimat kiasan (Malhas et al., 2022; Malhas et al., 2023).",
    )
    add_para(
        doc,
        "Perkembangan Large Language Model (LLM) memang mempermudah penyusunan jawaban otomatis, namun pemakaian LLM secara langsung "
        "tanpa penelusuran dokumen pendukung rawan menghasilkan jawaban yang keliru atau halusinasi (Gao et al., 2023; Fan et al., 2024). "
        "Pada ranah informasi keislaman, kekeliruan pengutipan dalil maupun ketidakmampuan model menahan diri ketika sumber tidak mencukupi "
        "merupakan risiko serius yang telah dibuktikan dalam studi evaluasi keandalan LLM keagamaan oleh Atif et al. (2025). "
        "Oleh karena itu, arsitektur Retrieval-Augmented Generation (RAG) menjadi pendekatan yang tepat karena membatasi LLM untuk "
        "menyusun ringkasan hanya dari dokumen rujukan yang berhasil ditemukan pada tahap retrieval beserta sitasi eksplisitnya (Lewis et al., 2020; Barnett et al., 2024).",
    )
    add_para(
        doc,
        "Keberhasilan sistem RAG sangat ditentukan oleh mutu komponen pencariannya (retriever) dalam memilih potongan dalil dan artikel fatwa "
        "yang paling relevan pada peringkat teratas (Finardi et al., 2024; Yu et al., 2024). Pendekatan klasik seperti TF-IDF dan BM25 masih "
        "banyak dipakai sebagai baseline karena cepat dan akurat saat kata kueri sama persis dengan dokumen (Robertson & Zaragoza, 2009), "
        "sedangkan varian BM25+ memperbaiki penalti pada dokumen berukuran panjang (Lv & Zhai, 2011). Untuk menangkap kemiripan makna "
        "tanpa bergantung pada kata yang identik, berkembang metode representasi terdistribusi seperti Word2Vec (Mikolov et al., 2013) dan "
        "Doc2Vec (Le & Mikolov, 2014), model ekspansi sparse neural SPLADE (Formal et al., 2021), hingga bi-encoder dense multibahasa "
        "seperti Multilingual-E5 (Wang et al., 2024), BGE-M3 (Chen et al., 2024), dan Nomic-Embed-v2-MoE berbasis Mixture-of-Experts "
        "(Nussbaum & Duderstadt, 2025). Selain itu, penggabungan peringkat lintas metode memakai Reciprocal Rank Fusion (Cormack et al., 2009) "
        "serta pemeringkatan ulang dua tahap menggunakan Cross-Encoder (Nogueira & Cho, 2019; Lin et al., 2021) sering dimanfaatkan untuk "
        "meningkatkan presisi hasil teratas.",
    )
    add_para(
        doc,
        "Berdasarkan kebutuhan pengguna Indonesia dan konsistensi pengembangan sistem berbahasa Indonesia, penelitian ini "
        "membangun korpus murni berbahasa Indonesia yang diambil langsung dari edisi Bahasa Indonesia islamqa.info, terjemahan Al-Qur'an "
        "resmi Kementerian Agama RI, serta koleksi hadis berbahasa Indonesia. Kami mengevaluasi 12 metode retrieval secara terpisah "
        "pada ketiga jenis dataset tersebut untuk memahami perilaku masing-masing korpus, merancang perbaikan berbasis temuan eksperimen "
        "(improving), menguji lima LLM lokal sebagai generator jawaban, dan mengintegrasikan metode terbaik ke dalam antarmuka web AL-MIZAN.",
    )

    # ------------------------------------------------------------ BAB 2 TINJAUAN PUSTAKA
    add_heading_1(doc, "2. TINJAUAN PUSTAKA")
    add_para(
        doc,
        "Metode pencarian teks secara umum dapat dibagi menjadi kelompok pencocokan leksikal, representasi semantik, serta "
        "pendekatan gabungan dan pemeringkatan ulang (Zhao et al., 2022; Thakur et al., 2021). Pada kelompok leksikal, TF-IDF memberi bobot "
        "berdasarkan kekerapan kata di dokumen dan kelangkaannya di seluruh korpus, sementara BM25 Okapi menambahkan fungsi saturasi "
        "frekuensi istilah dan normalisasi panjang dokumen (Robertson & Zaragoza, 2009). Lv & Zhai (2011) menunjukkan bahwa BM25 standar "
        "cenderung memberi penalti berlebih pada dokumen panjang yang hanya memuat sedikit kecocokan kata, sehingga mereka mengusulkan "
        "BM25+ dengan batas bawah skor positif untuk setiap kemunculan kata kueri.",
    )
    add_para(
        doc,
        "Untuk menjembatani perbedaan sinonim, Word2Vec mempelajari vektor kata dari konteks lokal (Mikolov et al., 2013), sedangkan "
        "Doc2Vec (PV-DBOW) memperluasnya ke tingkat dokumen dengan mempertahankan identifikasi paragraf selama pelatihan (Le & Mikolov, 2014). "
        "Pada ranah transformer, SPLADE memprediksi bobot perluasan istilah di ruang kosakata masked language model sehingga tetap "
        "menghasilkan indeks jarang (sparse) yang kompatibel dengan struktur pencarian terbalik namun peka terhadap sinonim (Formal et al., 2021). "
        "Sementara itu, model bi-encoder dense memetakan kueri dan dokumen ke vektor padat berdimensi tetap dan melampaui metode leksikal pada "
        "benchmark multibahasa seperti MTEB dan BEIR (Karpukhin et al., 2020; Muennighoff et al., 2023; Wang et al., 2024; Chen et al., 2024). "
        "Nussbaum & Duderstadt (2025) kemudian memadukan arsitektur Mixture-of-Experts pada Nomic-Embed-v2-MoE guna memperkuat pemrosesan lintas bahasa.",
    )
    add_para(
        doc,
        "Penggabungan hasil leksikal dan semantik melalui Reciprocal Rank Fusion (RRF) banyak diteliti karena tidak memerlukan normalisasi "
        "skor mentah (Cormack et al., 2009; Mala et al., 2025). Kandidat teratas hasil pencarian tahap awal dapat diurutkan ulang oleh "
        "Cross-Encoder yang memproses pasangan kueri dan dokumen secara bersama-sama (Nogueira & Cho, 2019; Sawarkar et al., 2024). "
        "Pada domain teks Islami, riset shared task Qur'an QA (Malhas et al., 2022; 2023) serta QIAS 2025 dan Fanar (Abu Ahmad et al., 2025; "
        "Abbas et al., 2026) menekankan bahwa penyertaan sitasi ayat dan hadis terverifikasi sangat krusial untuk mencegah jawaban fiktif "
        "sewaktu RAG dijalankan dengan model bahasa lokal berukuran kecil (Es et al., 2023; Liu et al., 2024; Zhu et al., 2025).",
    )

    # ------------------------------------------------------------ BAB 3 METODE PENELITIAN
    add_heading_1(doc, "3. METODE PENELITIAN")
    add_heading_2(doc, "3.1 Material dan Sumber Data Bahasa Indonesia")
    add_para(
        doc,
        "Berbeda dari iterasi awal yang masih memakai teks berbahasa Inggris, seluruh korpus dalam penelitian ini disusun penuh "
        "dalam Bahasa Indonesia dari tiga sumber utama guna menjawab kebutuhan pengguna lokal serta menyamakan bahasa kueri dan dokumen. "
        "Rincian jumlah dokumen sebelum dan sesudah penyaringan (filtering) untuk tiap kategori disajikan pada Tabel 1, Tabel 2, dan Tabel 3.",
    )

    # Tabel 1: IslamQA ID per 11 Kategori
    add_table_caption(doc, "Tabel 1. Rincian Jumlah Dokumen IslamQA Bahasa Indonesia (https://islamqa.info/id) per Kategori")
    iq_cats = stats["islamqa"]["category_distribution"]
    t1_rows = [[str(i + 1), cat, fmt_int_id(cnt), fmt_id(100.0 * cnt / stats["islamqa"]["clean_documents"], 2) + "%"]
               for i, (cat, cnt) in enumerate(iq_cats.items())]
    t1_rows.append(["-", "Total Dokumen Bersih (dari 5.970 URL sitemap; 2 dokumen kosong/pendek difilter)", fmt_int_id(stats["islamqa"]["clean_documents"]), "100,00%"])
    add_styled_table(
        doc,
        ["No", "Kategori Utama IslamQA ID", "Jumlah Dokumen", "Proporsi"],
        t1_rows,
        col_widths=[0.45, 3.85, 1.15, 1.00],
        right_align_cols={0, 2, 3},
        highlight_rows={len(t1_rows) - 1},
        font_size=8.8,
    )

    # Tabel 2: Al-Qur'an ID
    add_table_caption(doc, "Tabel 2. Rincian Dataset Al-Qur'an Terjemahan Kemenag RI (AlQuran Cloud API: id.indonesian)")
    q_rev = stats["quran"]["revelation_distribution"]
    t2_rows = [
        ["Makkiyah (Turun sebelum hijrah)", fmt_int_id(q_rev.get("Makkiyah", 0)), fmt_id(100.0 * q_rev.get("Makkiyah", 0) / 6236, 2) + "%"],
        ["Madaniyah (Turun sesudah hijrah)", fmt_int_id(q_rev.get("Madaniyah", 0)), fmt_id(100.0 * q_rev.get("Madaniyah", 0) / 6236, 2) + "%"],
        ["Total Korpus Al-Qur'an ID (114 Surah, 30 Juz, 0 difilter)", "6.236", "100,00%"],
    ]
    add_styled_table(
        doc,
        ["Kategori Klasifikasi Ayat", "Jumlah Ayat", "Proporsi"],
        t2_rows,
        col_widths=[3.80, 1.35, 1.30],
        right_align_cols={1, 2},
        highlight_rows={2},
        font_size=8.8,
    )

    # Tabel 3: Hadis ID
    add_table_caption(doc, "Tabel 3. Rincian Dataset Hadis Bahasa Indonesia (fawazahmed0/hadith-api edisi ind-*) per Kitab")
    bk_list = stats["hadith"]["book_breakdown"]
    t3_rows = [
        [b["book_name"], fmt_int_id(b["raw_count"]), fmt_int_id(b["dropped_no_id"]), fmt_int_id(b["clean_count"])]
        for b in bk_list
    ]
    t3_rows.append([
        "Total 5 Kitab Hadis ID",
        fmt_int_id(stats["hadith"]["raw_hadiths"]),
        fmt_int_id(stats["hadith"]["dropped_no_indonesian_or_dup"]),
        fmt_int_id(stats["hadith"]["clean_hadiths"]),
    ])
    add_styled_table(
        doc,
        ["Nama Kitab Hadis", "Data Mentah", "Difilter (Tanpa Teks ID)", "Hadis Bersih (ID)"],
        t3_rows,
        col_widths=[2.45, 1.25, 1.45, 1.30],
        right_align_cols={1, 2, 3},
        highlight_rows={len(t3_rows) - 1},
        font_size=8.8,
    )
    gd = stats["hadith"]["grade_distribution"]
    add_para(
        doc,
        f"Secara kesahihan, 24.321 hadis bersih pada Tabel 3 terbagi menjadi Sahih sebanyak {fmt_int_id(gd.get('Sahih', 0))} hadis "
        f"(termasuk seluruh kitab Sahih al-Bukhari), Daif sebanyak {fmt_int_id(gd.get('Daif', 0))} hadis, Hasan Sahih sebanyak "
        f"{fmt_int_id(gd.get('Hasan Sahih', 0))} hadis, Hasan sebanyak {fmt_int_id(gd.get('Hasan', 0))} hadis, serta "
        f"{fmt_int_id(gd.get('Tidak Diketahui', 0))} entri tanpa label derajat. Total keseluruhan korpus bersih mencapai "
        f"{fmt_int_id(stats['summary']['total_clean_documents'])} dokumen Bahasa Indonesia. Selain korpus dokumen, disusun pula "
        f"ground truth berupa 60 soal uji tanya-jawab terstratifikasi di seluruh kategori utama (30 judul asli Q01–Q30 dan 30 kalimat "
        f"parafrase dengan sinonim sehari-hari P01–P30), {fmt_int_id(stats['qrels']['quran_pairs'])} pasangan sitasi ayat Al-Qur'an "
        f"dari {fmt_int_id(stats['qrels']['quran_unique_queries'])} artikel IslamQA, serta {fmt_int_id(stats['qrels']['hadith_pairs_total'])} "
        f"pasangan sitasi hadis dengan {fmt_int_id(stats['qrels']['hadith_pairs_verified'])} pasangan terverifikasi oleh pencocokan akar kata "
        f"Sastrawi pada {fmt_int_id(stats['qrels']['hadith_verified_unique_queries'])} artikel.",
    )

    add_heading_2(doc, "3.2 Metodologi Penelitian")
    add_para(
        doc,
        "Alur penelitian dirancang secara sistematis mulai dari proses pengumpulan data daring hingga implementasi sistem web RAG "
        "sebagaimana digambarkan pada Gambar 1.",
    )
    add_figure(
        doc,
        OUTPUTS_DIR / "flowchart_metodologi_v2.png",
        "Gambar 1. Diagram Alur Metodologi Penelitian AL-MIZAN v2 Mulai dari Pengumpulan Data hingga Implementasi Web.",
        width_in=6.1,
    )
    add_para(
        doc,
        "Tahap pertama adalah pengumpulan data dari tiga sumber: (1) scraping asinkron terhadap seluruh 5.970 URL jawaban pada "
        "sitemap resmi https://islamqa.info/id menggunakan ekstraktor struktur JSON-LD (QAPage) dan jejak breadcrumb kategori, "
        "(2) pengambilan teks Arab Uthmani dan terjemahan resmi Kemenag RI dari AlQuran Cloud API (id.indonesian), serta "
        "(3) pengumpulan lima kitab hadis edisi Bahasa Indonesia (ind-bukhari, ind-nasai, ind-abudawud, ind-ibnmajah, ind-tirmidhi) "
        "beserta teks Arabnya dari fawazahmed0/hadith-api. Pada tahap filtering, dua artikel IslamQA yang kosong/terlalu pendek dan "
        "2.404 entri hadis yang tidak memiliki terjemahan Bahasa Indonesia dikeluarkan sehingga hanya menyisakan dokumen bersih berbahasa Indonesia.",
    )
    add_para(
        doc,
        "Pada tahap preprocessing untuk metode berbasis kata dan model terdistribusi, teks dibersihkan menjadi huruf kecil, ditokenisasi "
        "pola alfanumerik, disaring dengan daftar stopword Bahasa Indonesia baku, serta distemming memakai Sastrawi yang di-cache. "
        "Sebanyak 12 metode retrieval yang terbagi merata ke dalam empat kategori (masing-masing tiga metode) kemudian dievaluasi terpisah "
        "pada ketiga dataset (60 soal uji IslamQA ID, 300 kueri terstratifikasi Al-Qur'an ID, dan 300 kueri terverifikasi Hadis ID):",
    )
    cat_bullets = [
        ("1. Leksikal / Sparse: ", "TF-IDF Sublinear Cosine, BM25 Okapi, dan BM25+ (Robertson & Zaragoza, 2009; Lv & Zhai, 2011)."),
        ("2. Distributional & Neural Sparse: ", "Word2Vec berbobot TF-IDF (vector_size=200), Doc2Vec PV-DBOW (vector_size=200, epochs=25) "
         "yang dilatih langsung pada korpus Indonesia kami, serta Multilingual SPLADE (opensearch-neural-sparse-encoding-multilingual-v1)."),
        ("3. Dense Bi-Encoder Multilingual: ", "Multilingual-E5-Small (384 dimensi), Nomic-Embed-v2-MoE (768 dimensi via Ollama), dan BGE-M3 (1.024 dimensi)."),
        ("4. Hybrid Fusion & Reranking: ", "Hybrid RRF setara (k=60) yang menggabungkan BM25 + dense terbaik, Weighted 3-Way Hybrid "
         "(BM25+ + SPLADE + dense terbaik), dan Two-Stage Cross-Encoder Reranking (cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 pada Top-50 kandidat)."),
    ]
    for b_lead, b_body in cat_bullets:
        pb = add_para(doc, size=10.5, space_after=3, line_spacing=1.2)
        pb.paragraph_format.left_indent = Inches(0.25)
        add_run(pb, b_lead, bold=True, size=10.5)
        add_run(pb, b_body, size=10.5)

    add_para(
        doc,
        "Metrik evaluasi retrieval meliputi Recall@5, Recall@10, MRR@10, nDCG@10, MAP@10, dan latensi per kueri (ms), dengan "
        "skor komposit makro lintas tiga dataset dihitung sebagai 0,40×MRR@10 + 0,30×nDCG@10 + 0,30×Recall@10. Berdasarkan analisis fakta "
        "keunggulan dan kelemahan tiap metode di ketiga dataset, kami menjalankan eksperimen lanjutan (improving) dengan Multi-View "
        "Weighted Ensemble. Selanjutnya, retriever tunggal terbaik dipakai untuk menyusun konteks identik Top-3 (3 tanya-jawab, 3 ayat, 3 hadis) "
        "bagi 30 soal uji parafrase untuk menguji lima LLM lokal (Gemma 3 4B, Qwen 2.5 3B, Granite 3.3 2B, Phi-3.5 Mini 3.8B, dan Llama 3.2 3B) "
        "memakai metrik presisi sitasi, tingkat sitasi, rata-rata halusinasi sitasi, context faithfulness, keselarasan jawaban (answer similarity), "
        "ROUGE-L F1, dan latensi per jawaban.",
    )

    # ------------------------------------------------------------ BAB 4 HASIL PENELITIAN
    add_heading_1(doc, "4. HASIL PENELITIAN")
    add_heading_2(doc, "4.1 Exploratory Data Analysis (EDA)")
    add_para(
        doc,
        "Analisis eksplorasi dilakukan terhadap distribusi kategori dan panjang kata pada ketiga korpus bersih berbahasa Indonesia "
        "(Gambar 2 dan Tabel 4). Terlihat ketimpangan topik yang cukup mencolok pada korpus IslamQA ID: bidang Fiqih dan Usul Fiqih "
        "mendominasi hingga 64,91% (3.874 dari 5.968 artikel), jauh melampaui Fiqih Keluarga (533 artikel) dan Akidah (517 artikel). "
        "Sementara itu, korpus Hadis ID memiliki porsi kata terbesar secara total karena setiap hadis memuat rantai sanad dan matan panjang "
        "(rata-rata 103,99 kata dengan ukuran kosakata 32.002 token unik), berbeda tajam dengan ayat Al-Qur'an ID yang jauh lebih ringkas "
        "(rata-rata 24,39 kata per ayat dan hanya 6.815 token unik).",
    )
    add_figure(
        doc,
        OUTPUTS_DIR / "eda_corpus_distribution.png",
        "Gambar 2. Distribusi Kategori dan Jumlah Dokumen Bersih pada Ketiga Korpus Bahasa Indonesia.",
        width_in=6.5,
    )

    add_table_caption(doc, "Tabel 4. Statistik Panjang Kata dan Ukuran Kosakata per Korpus Bahasa Indonesia")
    iq_s = stats["islamqa"]["search_text_stats"]
    iq_j = stats["islamqa"]["jawaban_stats"]
    q_s = stats["quran"]["text_id_stats"]
    h_s = stats["hadith"]["text_id_stats"]
    t4_rows = [
        ["IslamQA ID (Judul + Pertanyaan)", fmt_int_id(iq_s["count"]), fmt_int_id(iq_s["vocab_size"]), fmt_id(iq_s["mean_words"], 2), fmt_id(iq_s["median_words"], 1), fmt_id(iq_s["p95_words"], 1), fmt_int_id(iq_s["max_words"])],
        ["IslamQA ID (Teks Jawaban)", fmt_int_id(iq_j["count"]), fmt_int_id(iq_j["vocab_size"]), fmt_id(iq_j["mean_words"], 2), fmt_id(iq_j["median_words"], 1), fmt_id(iq_j["p95_words"], 1), fmt_int_id(iq_j["max_words"])],
        ["Al-Qur'an ID (Terjemahan Kemenag)", fmt_int_id(q_s["count"]), fmt_int_id(q_s["vocab_size"]), fmt_id(q_s["mean_words"], 2), fmt_id(q_s["median_words"], 1), fmt_id(q_s["p95_words"], 1), fmt_int_id(q_s["max_words"])],
        ["Hadis ID (5 Kitab Bersih)", fmt_int_id(h_s["count"]), fmt_int_id(h_s["vocab_size"]), fmt_id(h_s["mean_words"], 2), fmt_id(h_s["median_words"], 1), fmt_id(h_s["p95_words"], 1), fmt_int_id(h_s["max_words"])],
    ]
    add_styled_table(
        doc,
        ["Bagian Korpus", "Jumlah", "Kosakata", "Mean Kata", "Median", "P95", "Maks"],
        t4_rows,
        col_widths=[2.15, 0.75, 0.80, 0.78, 0.65, 0.65, 0.67],
        right_align_cols={1, 2, 3, 4, 5, 6},
        font_size=8.6,
    )

    add_heading_2(doc, "4.2 Hasil Evaluasi Retrieval (12 Metode pada 3 Dataset dan Contoh Hasil)")
    add_para(
        doc,
        "Tabel 5 merangkum performa lengkap seluruh 12 metode retrieval yang diuji pada dataset IslamQA ID (Asli dan Parafrase), "
        "Al-Qur'an ID, dan Hadis ID, beserta nilai rata-rata makro dan waktu eksekusi per kueri. Visualisasi perbandingan lintas metode "
        "dan performa khusus per dataset disajikan pada Gambar 3 dan Gambar 4.",
    )

    add_table_caption(doc, "Tabel 5. Perbandingan Performa 12 Metode Retrieval pada 3 Dataset Bahasa Indonesia")
    t5_rows = []
    for idx_r, r in ret_df.iterrows():
        t5_rows.append([
            str(r["label"]),
            str(r["kategori"]).split(". ")[-1],
            fmt_id(float(r["islamqa_asli_mrr10"])),
            fmt_id(float(r["islamqa_para_mrr10"])),
            fmt_id(float(r["quran_mrr10"])),
            fmt_id(float(r["hadith_mrr10"])),
            fmt_id(float(r["macro_ndcg10"])),
            fmt_id(float(r["macro_r10"])),
            fmt_id(float(r["macro_composite"])),
            fmt_id(float(r["avg_latency_ms"]), 1),
        ])
    add_styled_table(
        doc,
        ["Metode", "Kategori", "Asli", "Para", "Qur'an", "Hadis", "nDCG", "R@10", "Comp.", "ms"],
        t5_rows,
        col_widths=[1.48, 0.92, 0.49, 0.49, 0.50, 0.49, 0.49, 0.49, 0.52, 0.43],
        right_align_cols={2, 3, 4, 5, 6, 7, 8, 9},
        highlight_rows={0},
        font_size=7.8,
    )
    add_figure(
        doc,
        OUTPUTS_DIR / "eval_retrieval_12metode.png",
        "Gambar 3. Perbandingan Skor Macro MRR@10, nDCG@10, dan Composite Score pada 12 Metode Retrieval.",
        width_in=6.3,
    )
    add_figure(
        doc,
        OUTPUTS_DIR / "eval_retrieval_per_dataset.png",
        "Gambar 4. Peta Panas Performa MRR@10 Tiap Metode pada Masing-Masing Dataset Bahasa Indonesia.",
        width_in=6.0,
    )

    add_para(
        doc,
        "Hasil pada Tabel 5 dan Gambar 4 memperlihatkan karakteristik yang sangat berbeda di antara ketiga dataset:",
    )
    ds_insights = [
        ("a) Dataset IslamQA ID (Soal Asli vs Parafrase): ",
         "Pada 30 soal asli yang memakai judul artikel persis, hampir seluruh metode berkinerja tinggi (MRR@10 antara 0,8398 hingga 1,0000). "
         "Namun ketika diuji pada 30 soal parafrase yang mengganti kata kunci dengan sinonim sehari-hari, seluruh metode leksikal langsung merosot "
         "(TF-IDF turun ke 0,1243; BM25 ke 0,2329; BM25+ ke 0,2365). Sebaliknya, model dense multibahasa mampu menjaga akurasi, dengan BGE-M3 "
         "mencatat MRR@10 parafrase tertinggi 0,5905 dan Nomic-Embed-v2-MoE sebesar 0,5006. Doc2Vec (0,2361) dan SPLADE (0,2233) mampu mengimbangi "
         "BM25 pada parafrase, tetapi jauh tertinggal dibanding bi-encoder berkapasitas besar."),
        ("b) Dataset Al-Qur'an ID: ",
         "Pada pencarian 300 judul tanya-jawab terhadap 6.236 ayat Al-Qur'an, Nomic-Embed-v2-MoE unggul paling jauh dengan MRR@10 sebesar 0,2007 "
         "(+32% di atas BGE-M3 sebesar 0,1515 dan +67% di atas BM25+ sebesar 0,1203). Sebaliknya, Doc2Vec jatuh sangat rendah ke 0,0379 karena "
         "setiap ayat hanya berisi rata-rata 24 kata, terlalu pendek untuk melatih vektor paragraf PV-DBOW yang stabil."),
        ("c) Dataset Hadis ID: ",
         "Seluruh metode menghasilkan skor mutlak lebih rendah pada hadis (MRR@10 tertinggi 0,0732 oleh Hybrid RRF BM25 + Nomic-v2), "
         "lebih besar dibandingkan seluruh metode tunggal seperti Nomic-v2 (0,0599), BGE-M3 (0,0603), maupun BM25 (0,0380). Penyebabnya, "
         "teks hadis didominasi rangkaian sanad dan istilah fikih konkret sehingga kecocokan kata kunci persis tetap dibutuhkan untuk "
         "menyaring 24.321 hadis berukuran panjang (median 81 kata), sementara makna kueri tetap ditopang oleh vektor semantik."),
    ]
    for lead, body in ds_insights:
        pi = add_para(doc, size=10.5, space_after=4, line_spacing=1.22)
        pi.paragraph_format.left_indent = Inches(0.18)
        add_run(pi, lead, bold=True, size=10.5)
        add_run(pi, body, size=10.5)

    add_para(
        doc,
        "Untuk melengkapi angka evaluasi tersebut, Tabel 6 menyajikan contoh hasil pencarian yang berhasil (Benar) maupun keliru (Salah) "
        "dari ketiga dataset beserta nomor identitas ground truth (GT) dan tiga dokumen teratas yang dikembalikan oleh metode BM25, Doc2Vec, SPLADE, dan Nomic-v2.",
    )

    add_table_caption(doc, "Tabel 6. Contoh Hasil Pencarian Benar dan Salah Lintas 3 Dataset (ID Ground Truth vs Top-3 Dikembalikan)")
    # Ambil tepat 12 contoh terkurasi dari eval_retrieval_examples.json (2 benar + 2 salah per 3 dataset)
    ex_pick = [
        ("IslamQA ID", "islamqa_parafrase", "P04", "Benar"),
        ("IslamQA ID", "islamqa_parafrase", "P14", "Benar"),
        ("IslamQA ID", "islamqa_parafrase", "P01", "Salah"),
        ("IslamQA ID", "islamqa_parafrase", "P10", "Salah"),
        ("Al-Qur'an ID", "quran", "390", "Benar"),
        ("Al-Qur'an ID", "quran", "5538", "Benar"),
        ("Al-Qur'an ID", "quran", "1050", "Salah"),
        ("Al-Qur'an ID", "quran", "1245", "Salah"),
        ("Hadis ID", "hadith", "132420", "Benar"),
        ("Hadis ID", "hadith", "140208", "Benar"),
        ("Hadis ID", "hadith", "251", "Salah"),
        ("Hadis ID", "hadith", "329", "Salah"),
    ]
    t6_rows = []
    benar_rows = set()
    for r_idx, (ds_lbl, ds_key, qid_target, _) in enumerate(ex_pick):
        item = next(x for x in ex_data["examples"][ds_key] if str(x["query_id"]) == qid_target)
        gt_str = ", ".join(item["ground_truth_ids"][:3])
        if len(item["ground_truth_ids"]) > 3:
            gt_str += ", ..."
        top3_lines = (
            f"BM25: {', '.join(item['methods']['bm25']['top5_ids'][:3])}\n"
            f"Doc2Vec: {', '.join(item['methods']['doc2vec']['top5_ids'][:3])}\n"
            f"SPLADE: {', '.join(item['methods']['splade']['top5_ids'][:3])}\n"
            f"Nomic-v2: {', '.join(item['methods']['nomic_v2']['top5_ids'][:3])}"
        )
        # Cek apakah GT berada pada Top-5 Nomic-v2 atau Hit Rank
        nv_rank = item["methods"]["nomic_v2"]["hit_rank"]
        status_txt = f"Benar (Rank {nv_rank})" if (nv_rank and nv_rank <= 5) else "Salah (GT >5)"
        if nv_rank and nv_rank <= 5:
            benar_rows.add(r_idx)
        q_short = item["query_text"]
        if len(q_short) > 65:
            q_short = q_short[:62] + "..."
        t6_rows.append([ds_lbl, f"{qid_target}: {q_short}", gt_str, top3_lines, status_txt])

    add_styled_table(
        doc,
        ["Dataset", "ID & Teks Kueri", "ID Ground Truth", "Top-3 ID Dikembalikan (Per Metode)", "Status (Nomic)"],
        t6_rows,
        col_widths=[0.85, 1.85, 0.90, 2.05, 0.80],
        highlight_rows=benar_rows,
        font_size=7.6,
    )

    add_para(
        doc,
        "Dari Tabel 6 tampak pola yang jelas: pada soal parafrase P04 ('mengganti utang ibadah wajib yang terlewat di masa lalu') dan P14 "
        "('memelihara pahala saum di lingkungan penuh godaan'), BM25, Doc2Vec, dan SPLADE meleset karena kueri memakai istilah 'utang ibadah' "
        "dan 'saum' alih-alih kata 'qadha shalat' atau 'puasa', sedangkan Nomic-v2 langsung menempatkan dokumen GT 72216 dan 93723 pada peringkat 1. "
        "Hal serupa terjadi pada Al-Qur'an ID (kueri 390 dan 5538, menemukan ayat QS 19:60 dan 24:31 pada peringkat 1) dan Hadis ID "
        "(kueri 132420 menemukan tirmidhi:1089 pada peringkat 1). Sebaliknya, kegagalan pada contoh 'Salah' umumnya dipicu dua sebab: "
        "(1) dokumen pemenang semantik berada di topik berdekatan tetapi beda kasus, misalnya kueri P10 ('menahan lapar dan dahaga namun "
        "melalaikan shalat') mengembalikan artikel puasa lain (205789) alih-alih 37820; atau (2) pada Hadis dan Al-Qur'an seperti kueri 1245 "
        "('ru'yat hilal dengan teropong') dan 329 ('hukum onani'), artikel IslamQA mengutip ayat/hadis secara analogi umum (misalnya QS 2:185 "
        "tentang puasa atau hadis tirmidhi:2777), sedangkan topik itu sendiri tidak disebutkan secara harfiah di teks ayat ataupun hadis.",
    )

    add_heading_2(doc, "4.3 Hasil Evaluasi Generasi Jawaban (5 Model LLM Lokal)")
    add_para(
        doc,
        "Tahap selanjutnya membandingkan lima model LLM lokal menggunakan konteks Bahasa Indonesia yang identik dari retriever terbaik "
        "Nomic-Embed-v2-MoE (di mana 19 dari 30 dokumen GT IslamQA masuk dalam Top-3 konteks). Hasil agregat dirangkum pada Tabel 7 dan Gambar 5.",
    )
    add_table_caption(doc, "Tabel 7. Perbandingan 5 Model LLM Lokal pada 30 Soal Parafrase Bahasa Indonesia")
    t7_rows = []
    for _, row in llm_df.iterrows():
        t7_rows.append([
            str(row["display_name"]),
            str(row["lab"]),
            fmt_id(float(row["citation_precision"]) * 100, 1) + "%",
            fmt_id(float(row["citation_rate"]) * 100, 1) + "%",
            fmt_id(float(row["hallucinated_citations"]), 2),
            fmt_id(float(row["context_faithfulness"])),
            fmt_id(float(row["answer_similarity"])),
            fmt_id(float(row["rouge_l_f1"])),
            fmt_id(float(row["latency_s"]), 2) + "s",
            fmt_id(float(row["composite_score"])),
        ])
    add_styled_table(
        doc,
        ["Model LLM", "Lab", "Presisi", "Cit. Rate", "Halusinasi", "Faithful", "Ans. Sim", "ROUGE-L", "Latensi", "Composite"],
        t7_rows,
        col_widths=[1.12, 0.72, 0.56, 0.56, 0.66, 0.56, 0.56, 0.56, 0.50, 0.67],
        right_align_cols={2, 3, 4, 5, 6, 7, 8, 9},
        highlight_rows={0},
        font_size=7.5,
    )
    add_figure(
        doc,
        OUTPUTS_DIR / "eval_llm_metode.png",
        "Gambar 5. Perbandingan Composite Score, Presisi Sitasi, Faithfulness, dan Latensi 5 Model LLM Lokal.",
        width_in=6.3,
    )
    add_para(
        doc,
        "Berdasarkan Tabel 7, Gemma 3 4B meraih peringkat pertama dengan Composite Score 0,7299. Keunggulan utamanya terlihat pada "
        "kepatuhan sitasi: 100% jawaban menyertakan rujukan valid (citation rate 100%) dengan presisi sitasi 95,99%, halusinasi ID rendah "
        "(0,27/soal), serta keselarasan semantik tertinggi dengan jawaban asli ulama (0,7015) dalam waktu 6,34 detik per soal. Qwen 2.5 3B "
        "menempati posisi kedua (0,6833), namun cenderung menciptakan ID sitasi palsu rata-rata 2,17 per soal. Sebaliknya, Llama 3.2 3B "
        "menjadi model tercepat (3,96 detik), tetapi paling sering mengabaikan perintah penyertaan tag sitasi (citation rate hanya 23,3%), "
        "sementara Phi-3.5 Mini 3.8B memiliki latensi paling lambat (12,51 detik/soal) dengan skor Composite 0,5182.",
    )

    add_heading_2(doc, "4.4 Implementasi Sistem Web AL-MIZAN v2")
    add_para(
        doc,
        "Model retrieval terbaik (Nomic-Embed-v2-MoE) dan LLM terbaik (Gemma 3 4B) diintegrasikan ke dalam aplikasi web AL-MIZAN v2 "
        "berbasis FastAPI dan antarmuka interaktif berbahasa Indonesia penuh. Pengguna dapat mengetik pertanyaan bebas atau memilih "
        "60 soal uji ground truth, membaca ringkasan AI streaming dengan verifikasi sitasi klik-langsung, menelusuri 114 surah Al-Qur'an, "
        "5 kitab hadis, 11 kategori IslamQA ID, serta memantau tabel perbandingan 12 IR × 5 LLM langsung dari panel evaluasi riset (Gambar 6 dan Gambar 7).",
    )
    add_figure(
        doc,
        OUTPUTS_DIR / "web_almizan_v2.png",
        "Gambar 6. Tampilan Halaman Utama Website AL-MIZAN v2 (Ayat & Hadis Hari Ini, Kategori & Korpus NLP, serta Pustaka Riset).",
        width_in=4.6,
    )
    add_figure(
        doc,
        OUTPUTS_DIR / "web_almizan_search_v2.png",
        "Gambar 7. Tampilan Hasil Pencarian & Ringkasan AI Streaming Berbasis Sitasi Terverifikasi.",
        width_in=4.1,
    )

    # ------------------------------------------------------------ BAB 5 PEMBAHASAN
    add_heading_1(doc, "5. PEMBAHASAN")
    add_heading_2(doc, "5.1 Analisis Keunggulan dan Keterbatasan Metode Berdasarkan Fakta Eksperimen")
    add_para(
        doc,
        "Temuan eksperimen menunjukkan tidak ada satu arsitektur tunggal yang merajai seluruh karakteristik dataset secara merata. "
        "Metode leksikal (BM25 dan BM25+) memiliki keunggulan kecepatan (8–10 ms) dan keandalan pada kueri harfiah (Asli MRR 0,9667), "
        "bahkan tetap berguna pada korpus Hadis ID ketika kata kunci fikih muncul secara eksplisit. Namun, keterbatasannya terlihat jelas "
        "saat kueri mengalami parafrase (Parafrase MRR hanya ~0,23). Metode distributional klasik Word2Vec dan Doc2Vec sangat cepat (<1 ms), "
        "tetapi dilatih dari awal pada korpus berukuran sedang (36.525 dokumen) sehingga belum cukup kuat menangkap konteks kalimat kompleks "
        "atau ayat Al-Qur'an yang sangat singkat (Doc2Vec Al-Qur'an MRR 0,0379).",
    )
    add_para(
        doc,
        "Sebaliknya, model neural sparse Multilingual SPLADE mampu mengekspansi istilah Indonesia (misalnya 'riba' memicu subword 'bank' "
        "dan 'uang'), namun pada korpus Al-Qur'an dan Hadis masih kalah dari bi-encoder dense karena perluasan token lintas kitab tafsir "
        "masih terbatas. Pada kelompok bi-encoder, perbedaan kapasitas sangat menentukan: E5-Small (384 dimensi) kalah cukup jauh "
        "(Composite 0,2601) dibanding Nomic-Embed-v2-MoE (0,3543) dan BGE-M3 (0,3534). Fakta menarik lainnya, Cross-Encoder Rerank memakai "
        "mmarco-mMiniLMv2-L12-H384-v1 justru menurunkan skor Nomic-v2 dari 0,3543 menjadi 0,2976 sekaligus memperlambat pencarian 5,5 kali "
        "lipat (194,1 ms). Hal ini membuktikan bahwa pemeringkat ulang berkapasitas kecil (12 layer MiniLM) belum memahami istilah serapan "
        "syariat Arab-Indonesia sebaik model embedding MoE berkapasitas lebih besar.",
    )

    add_heading_2(doc, "5.2 Improving Berbasis Temuan Eksperimen (Multi-View Weighted Ensemble)")
    add_para(
        doc,
        "Dari hasil Bab 4 ditemukan fakta penting: pertama, penggabungan BM25 + Nomic-v2 dengan bobot RRF setara (Hybrid RRF) memang "
        "menghasilkan MRR@10 Hadis terbaik di antara 12 metode awal (0,0732), tetapi bobot BM25 yang setara justru menyeret turun performa "
        "Parafrase dari 0,5006 menjadi 0,3530. Kedua, Nomic-v2 unggul mutlak pada Al-Qur'an ID (0,2007), sementara BGE-M3 unggul tertinggi "
        "pada Parafrase IslamQA ID (0,5905). Berangkat dari dua temuan ini, kami melakukan dua tahap improving: (1) menurunkan bobot leksikal "
        "lewat Weighted 3-Way Hybrid (BM25+ + SPLADE + Nomic-v2) yang langsung mengangkat skor Macro Composite dari 0,3207 menjadi 0,3499, "
        "dan (2) merancang Multi-View Weighted Ensemble (MV1–MV3) yang memadukan Nomic-v2, BGE-M3, dan sinyal kecil BM25+ (Tabel 8 dan Gambar 8).",
    )

    add_table_caption(doc, "Tabel 8. Hasil Ablasi Improving dari Baseline Leksikal hingga Multi-View Weighted Ensemble")
    t8_rows = [
        [
            str(r["config"]),
            fmt_id(float(r["macro_mrr10"])),
            fmt_id(float(r["macro_ndcg10"])),
            fmt_id(float(r["macro_recall10"])),
            fmt_id(float(r["macro_composite"])),
        ]
        for _, r in ab_df.iterrows()
    ]
    hl_ab = {i for i, r in ab_df.iterrows() if str(r["config"]).startswith("MV1")}
    add_styled_table(
        doc,
        ["Konfigurasi Metode", "Macro MRR@10", "Macro nDCG@10", "Macro Recall@10", "Macro Composite"],
        t8_rows,
        col_widths=[2.75, 0.90, 0.90, 0.95, 0.95],
        right_align_cols={1, 2, 3, 4},
        highlight_rows=hl_ab,
        font_size=8.4,
    )
    add_figure(
        doc,
        OUTPUTS_DIR / "eval_improving_comparison.png",
        "Gambar 8. Peningkatan Performa Hasil Improving dari BM25+ ke RRF Setara, Weighted 3-Way, hingga Multi-View MV1.",
        width_in=6.2,
    )
    add_para(
        doc,
        "Tabel 8 membuktikan efektivitas perbaikan berbasis data tersebut: konfigurasi MV1 (0,45 Nomic-v2 + 0,45 BGE-M3 + 0,10 BM25+) "
        "mencapai Macro Composite tertinggi sebesar 0,3817 (naik +42,2% dari BM25+ 0,2685 dan +7,7% di atas Nomic-v2 tunggal 0,3543). "
        "Secara spesifik, MV1 mengangkat MRR@10 Hadis dari 0,0599 menjadi 0,0817, MRR@10 Parafrase dari 0,5006 menjadi 0,6026, serta "
        "mempertahankan Al-Qur'an pada puncak 0,2007. Untuk operasional aplikasi web lokal di perangkat dengan batas VRAM 6 GB bersama "
        "LLM Gemma 3 4B, sistem produksi tetap memakai Nomic-Embed-v2-MoE tunggal lewat Ollama agar hemat memori dan responsif (~35 ms), "
        "sedangkan konfigurasi MV1 direkomendasikan bila sistem dipasang pada server dengan kapasitas VRAM lebih besar.",
    )

    # ------------------------------------------------------------ BAB 6 KESIMPULAN DAN SARAN
    add_heading_1(doc, "6. KESIMPULAN DAN SARAN")
    add_para(
        doc,
        "Penelitian ini berhasil membangun sistem pencarian dan tanya-jawab pengetahuan Islami AL-MIZAN v2 menggunakan korpus 100% "
        "berbahasa Indonesia berjumlah 36.525 dokumen (5.968 IslamQA ID, 6.236 ayat Al-Qur'an Kemenag RI, dan 24.321 hadis bersih). "
        "Dari evaluasi 12 metode retrieval lintas empat kategori pada tiga dataset terpisah, Nomic-Embed-v2-MoE keluar sebagai metode tunggal "
        "terbaik dengan Macro Composite 0,3543 dan latensi rata-rata 35,3 ms, sementara BGE-M3 mencatat skor tertinggi pada kueri parafrase "
        "(0,5905). Melalui eksperimen improving Multi-View Weighted Ensemble (0,45 Nomic-v2 + 0,45 BGE-M3 + 0,10 BM25+), kinerja sistem "
        "berhasil dinaikkan lagi hingga Macro Composite 0,3817 dengan MRR@10 Hadis terbaik sebesar 0,0817. Di tahap generasi jawaban RAG, "
        "Gemma 3 4B terbukti paling andal di antara lima LLM lokal (Composite 0,7299 dan presisi sitasi 95,99%). Untuk pengembangan "
        "lanjutan, korpus hadis dapat dilengkapi dengan kitab Sahih Muslim, menggunakan reranker multibahasa berkapasitas besar seperti "
        "bge-reranker-v2-m3 sebagai pengganti MiniLM, serta melakukan pengujian langsung bersama ahli syariah.",
    )

    # ------------------------------------------------------------ DAFTAR PUSTAKA
    add_heading_1(doc, "DAFTAR PUSTAKA")
    refs = [
        "Abbas, U., Ouzani, M., Eltabakh, M. Y., Sinan, O., Bhatia, G., Mubarak, H., Hawasly, M., Hashim, M. Q., Darwish, K., & Alam, F. (2026). Fanar: An Arabic-centric multimodal generative AI platform. arXiv:2501.13944.",
        "Abu Ahmad, M., Ballout, M., Abu Ahmad, R., & Bruni, E. (2025). Transformer Tafsir at QIAS 2025 shared task: Hybrid retrieval-augmented generation for Islamic jurisprudence question answering. arXiv:2507.17782.",
        "AlQuran Cloud. (n.d.). AlQuran Cloud API: Indonesian Translation Edition (id.indonesian) [Data set]. https://alquran.cloud/api",
        "Atif, F., Askarbekuly, N., Darwish, K., & Choudhury, M. (2025). Sacred or synthetic? Evaluating LLM reliability and abstention for religious questions. Proceedings of NAACL-HLT 2025, 4247–4265.",
        "Barnett, S., Kurniawan, S., Thudumu, S., Brannelly, Z., & Abdelrazek, M. (2024). Seven failure points when engineering a retrieval augmented generation system. Proceedings of CAIN 2024, 194–199.",
        "Bashir, M. H., Azmi, A. M., Nawaz, H., Zaghouani, W., Diab, M., Al-Fuqaha, A., & Qadir, J. (2023). Arabic natural language processing for Qur'anic research: A systematic review. Artificial Intelligence Review, 56(7), 6801–6854.",
        "Chen, J., Xiao, S., Zhang, P., Luo, K., Lian, D., & Liu, Z. (2024). M3-Embedding: Multi-linguality, multi-functionality, multi-granularity text embeddings through self-knowledge distillation. arXiv:2402.03216.",
        "Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. Proceedings of SIGIR 2009, 758–759.",
        "Es, S., James, J., Espinosa-Anke, L., & Schockaert, S. (2023). RAGAS: Automated evaluation of retrieval augmented generation. arXiv:2309.15217.",
        "Fan, W., Ding, Y., Ning, L., Wang, S., Li, H., Yin, D., Chua, T.-S., & Li, Q. (2024). A survey on RAG meeting LLMs: Towards retrieval-augmented large language models. Proceedings of KDD 2024, 6491–6501.",
        "fawazahmed0. (n.d.). Hadith API: Multilingual Hadith JSON Collection (ind-*) [Data set]. GitHub. https://github.com/fawazahmed0/hadith-api",
        "Finardi, P., Avila, L., Castaldoni, R., Gengo, P., Larcher, C., Piau, M., Costa, P., & Caridá, V. (2024). The chronicles of RAG: The retriever, the chunk and the generator. arXiv:2401.07883.",
        "Formal, T., Piwowarski, B., & Clinchant, S. (2021). SPLADE: Sparse lexical and expansion model for first stage ranking. Proceedings of SIGIR 2021, 2288–2292.",
        "Gao, Y., Xiong, Y., Gao, X., Jia, K., Pan, J., Bi, Y., Dai, Y., Sun, J., Wang, M., & Wang, H. (2023). Retrieval-augmented generation for large language models: A survey. arXiv:2312.10997.",
        "Gemma Team. (2025). Gemma 3 technical report. Google DeepMind. arXiv:2503.19786.",
        "IslamQA. (n.d.). Islam Question and Answer — Edisi Bahasa Indonesia [Data set]. https://islamqa.info/id",
        "Karpukhin, V., Oğuz, B., Min, S., Lewis, P., Wu, L., Edunov, S., Chen, D., & Yih, W.-t. (2020). Dense passage retrieval for open-domain question answering. Proceedings of EMNLP 2020, 6769–6781.",
        "Le, Q., & Mikolov, T. (2014). Distributed representations of sentences and documents. Proceedings of ICML 2014, 1188–1196.",
        "Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W.-t., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. Advances in Neural Information Processing Systems (NeurIPS 2020), 33, 9459–9474.",
        "Lin, J., Nogueira, R., & Yates, A. (2021). Pretrained transformers for text ranking: BERT and beyond. Morgan & Claypool.",
        "Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P. (2024). Lost in the middle: How language models use long contexts. Transactions of the ACL, 12, 157–173.",
        "Lv, Y., & Zhai, C. (2011). Lower-bounding term frequency normalization. Proceedings of CIKM 2011, 7–16.",
        "Mala, C. S., Gezici, G., & Giannotti, F. (2025). Hybrid retrieval for hallucination mitigation in large language models: A comparative analysis of dense and sparse retrievers. Journal of Intelligent Information Systems.",
        "Malhas, R., Mansour, W., & Elsayed, T. (2022). Qur'an QA 2022: Overview of the first Qur'an question answering shared task. Proceedings of OSACT 2022 at LREC, 79–87.",
        "Malhas, R., Mansour, W., & Elsayed, T. (2023). Qur'an QA 2023 shared task: Overview of passage retrieval and reading comprehension tasks over the Holy Qur'an. Proceedings of ArabicNLP 2023, 690–701.",
        "Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). Efficient estimation of word representations in vector space. arXiv:1301.3781.",
        "Muennighoff, N., Tazi, N., Magne, L., & Reimers, N. (2023). MTEB: Massive text embedding benchmark. Proceedings of EACL 2023, 2014–2037.",
        "Nogueira, R., & Cho, K. (2019). Passage re-ranking with BERT. arXiv:1901.04085.",
        "Nussbaum, Z., & Duderstadt, B. (2025). Training sparse mixture of experts text embedding models. arXiv:2502.07972.",
        "Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. Foundations and Trends in Information Retrieval, 3(4), 333–389.",
        "Sawarkar, K., Mangal, A., & Solanki, S. R. (2024). Blended RAG: Improving RAG (retriever-augmented generation) accuracy with semantic search and hybrid query-based retrievers. Proceedings of IEEE ICSC 2024.",
        "Thakur, N., Reimers, N., Rücklé, A., Srivastava, A., & Gurevych, I. (2021). BEIR: A heterogeneous benchmark for zero-shot evaluation of information retrieval models. NeurIPS Datasets and Benchmarks 2021.",
        "Wang, L., Yang, N., Huang, X., Yang, L., Majumder, R., & Wei, F. (2024). Multilingual E5 text embeddings: A technical report. arXiv:2402.05672.",
        "Yu, H., Gan, A., Zhang, K., Tong, S., Liu, Q., & Liu, Z. (2024). Evaluation of retrieval-augmented generation: A survey. arXiv:2405.07437.",
        "Zhao, W. X., Liu, J., Ren, R., & Wen, J.-R. (2022). Dense text retrieval based on pretrained language models: A survey. ACM Transactions on Information Systems, 42(4), 1–60.",
        "Zhu, Y., Yuan, H., Wang, S., Liu, J., Liu, W., Deng, C., Chen, H., Liu, Z., Dou, Z., & Wen, J.-R. (2025). Large language models for information retrieval: A survey. ACM Transactions on Information Systems.",
    ]
    for ref in refs:
        pr = add_para(doc, ref, size=9.5, align=WD_ALIGN_PARAGRAPH.LEFT, space_after=4, line_spacing=1.15)
        pr.paragraph_format.left_indent = Inches(0.30)
        pr.paragraph_format.first_line_indent = Inches(-0.30)

    doc.save(str(OUT_DOCX))
    print(f"[OK] Laporan DOCX final berhasil dibuat: {OUT_DOCX}")


if __name__ == "__main__":
    main()
