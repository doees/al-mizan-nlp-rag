"""Menyusun Laporan Final (.docx) AL-MIZAN v2 dengan mengkloning langsung template resmi:
Ketentuan/Format UAS FP Paper.docx, sekaligus memenuhi seluruh kriteria Penilaian UAS NLP.pdf,
Perintah.txt, dan catatan revisi dosen pada Laporan Progress 3.

Output identik:
- Laporan/Kelompok E.docx
- Laporan/Laporan Final FP NLP Group E.docx
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import docx
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_DOCX = ROOT / "Ketentuan" / "Format UAS FP Paper.docx"
OUTPUTS_DIR = ROOT / "outputs"
LAPORAN_DIR = ROOT / "Laporan"
OUT_PRIMARY = LAPORAN_DIR / "Kelompok E.docx"
OUT_LEGACY = LAPORAN_DIR / "Laporan Final FP NLP Group E.docx"

BODY_FONT = "Calibri"
ABSTRACT_FONT = "Times New Roman"
CODE_FONT = "Consolas"


# ---------------------------------------------------------------- XML / Style Helpers
def clear_template_body(doc: docx.Document) -> None:
    """Hapus seluruh paragraf dan tabel contoh dari template sambil menjaga sectPr & styles."""
    body = doc._body._body
    for child in list(body):
        if not child.tag.endswith("sectPr"):
            body.remove(child)


def set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=55, bottom=55, left=75, right=75) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def prevent_row_split(row) -> None:
    row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))


def repeat_header_row(row) -> None:
    row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))


def set_run_font(run, font_name: str, size_pt: float, bold=False, italic=False, color=(15, 23, 42)):
    run.font.name = font_name
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), font_name)
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = RGBColor(*color)
    return run


def add_para(
    doc,
    text: str = "",
    bold=False,
    italic=False,
    size=11.0,
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    space_after=5.5,
    space_before=0.0,
    line_spacing=1.18,
    font_name=BODY_FONT,
    style=None,
    color=(15, 23, 42),
):
    p = doc.add_paragraph(style=style) if style else doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = line_spacing
    if text:
        r = p.add_run(text)
        set_run_font(r, font_name, size, bold=bold, italic=italic, color=color)
    return p


def add_section_heading(doc, title: str):
    """Heading level 1 sesuai Format UAS FP Paper.docx (Calibri 14pt Bold)."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    set_run_font(r, BODY_FONT, 14.0, bold=True, color=(7, 56, 46))
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="2" w:color="0F766E"/></w:pBdr>'
    )
    p._p.get_or_add_pPr().append(pBdr)
    return p


def add_list_subhead(doc, title: str):
    """Subbab Methods (Material / Methodology) meniru List Paragraph 14pt Bold pada template."""
    p = doc.add_paragraph(style="List Paragraph")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(9)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    set_run_font(r, BODY_FONT, 14.0, bold=True, color=(15, 23, 42))
    return p


def add_subhead(doc, title: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    set_run_font(r, BODY_FONT, 12.0, bold=True, color=(11, 59, 46))
    return p


def add_figure(doc, img_path: Path, caption: str, width_in: float = 6.2):
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(5)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(7)
    r = p_cap.add_run(caption)
    set_run_font(r, BODY_FONT, 9.5, italic=True, color=(71, 85, 105))


def add_table_caption(doc, caption: str, align=WD_ALIGN_PARAGRAPH.LEFT):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(caption)
    set_run_font(r, BODY_FONT, 10.0, bold=True, color=(15, 23, 42))


def add_styled_table(
    doc,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    right_align_cols: set[int] | None = None,
    center_align_cols: set[int] | None = None,
    highlight_rows: set[int] | None = None,
    font_size: float = 8.8,
):
    right_align_cols = right_align_cols or set()
    center_align_cols = center_align_cols or set()
    highlight_rows = highlight_rows or set()

    table = doc.add_table(rows=1 + len(rows), cols=len(headers), style="Table Grid")
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    hdr_row = table.rows[0]
    repeat_header_row(hdr_row)
    prevent_row_split(hdr_row)
    for c_i, h_text in enumerate(headers):
        cell = hdr_row.cells[c_i]
        set_cell_shading(cell, "0B3B2E")
        set_cell_margins(cell, top=60, bottom=60, left=65, right=65)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        cell.width = Inches(col_widths[c_i])
        p = cell.paragraphs[0]
        p.alignment = (
            WD_ALIGN_PARAGRAPH.RIGHT
            if c_i in right_align_cols
            else (WD_ALIGN_PARAGRAPH.CENTER if c_i in center_align_cols else WD_ALIGN_PARAGRAPH.LEFT)
        )
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.05
        set_run_font(p.add_run(h_text), BODY_FONT, font_size, bold=True, color=(255, 255, 255))

    for r_i, row_vals in enumerate(rows):
        row = table.rows[r_i + 1]
        prevent_row_split(row)
        is_hl = r_i in highlight_rows
        bg = "DCFCE7" if is_hl else ("F8FAFC" if r_i % 2 == 1 else "FFFFFF")
        for c_i, val in enumerate(row_vals):
            cell = row.cells[c_i]
            set_cell_shading(cell, bg)
            set_cell_margins(cell, top=48, bottom=48, left=65, right=65)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            cell.width = Inches(col_widths[c_i])
            p = cell.paragraphs[0]
            p.alignment = (
                WD_ALIGN_PARAGRAPH.RIGHT
                if c_i in right_align_cols
                else (WD_ALIGN_PARAGRAPH.CENTER if c_i in center_align_cols else WD_ALIGN_PARAGRAPH.LEFT)
            )
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.08
            set_run_font(p.add_run(str(val)), BODY_FONT, font_size, bold=is_hl, color=(15, 23, 42))

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)
    return table


def add_pseudocode_box(doc, title: str, lines: list[str]):
    """Menambahkan kotak pseudocode terstruktur sesuai arahan template P31."""
    table = doc.add_table(rows=2, cols=1, style="Table Grid")
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    c0 = table.rows[0].cells[0]
    c0.width = Inches(6.50)
    set_cell_shading(c0, "EEF2F6")
    set_cell_margins(c0, top=55, bottom=55, left=95, right=95)
    prevent_row_split(table.rows[0])
    p0 = c0.paragraphs[0]
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(0)
    set_run_font(p0.add_run(title), BODY_FONT, 9.5, bold=True, color=(15, 23, 42))

    c1 = table.rows[1].cells[0]
    c1.width = Inches(6.50)
    set_cell_shading(c1, "F8FAFC")
    set_cell_margins(c1, top=70, bottom=70, left=95, right=95)
    prevent_row_split(table.rows[1])
    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p1.paragraph_format.space_before = Pt(0)
    p1.paragraph_format.space_after = Pt(0)
    p1.paragraph_format.line_spacing = 1.12
    set_run_font(p1.add_run("\n".join(lines)), CODE_FONT, 8.3, color=(15, 23, 42))

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(5)


def add_page_number_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(
        p.add_run("AL-MIZAN v2 — Kelompok E (FTMM Universitas Airlangga)   |   Halaman "),
        BODY_FONT,
        8.5,
        color=(100, 116, 139),
    )
    fldSimple = OxmlElement("w:fldSimple")
    fldSimple.set(qn("w:instr"), "PAGE")
    p._p.append(fldSimple)


def fmt_id(val: float, decimals: int = 4) -> str:
    return f"{val:.{decimals}f}".replace(".", ",")


def fmt_int_id(val: int) -> str:
    return f"{val:,}".replace(",", ".")


# ---------------------------------------------------------------- Main Builder
def main() -> None:
    if not TEMPLATE_DOCX.exists():
        raise FileNotFoundError(f"Template resmi tidak ditemukan: {TEMPLATE_DOCX}")

    LAPORAN_DIR.mkdir(parents=True, exist_ok=True)
    stats = json.loads((OUTPUTS_DIR / "data_collection_stats.json").read_text(encoding="utf-8"))
    ret_df = pd.read_csv(OUTPUTS_DIR / "eval_retrieval_metode.csv")
    long_df = pd.read_csv(OUTPUTS_DIR / "eval_retrieval_per_dataset.csv")
    ab_df = pd.read_csv(OUTPUTS_DIR / "eval_improving_ablation.csv")
    llm_df = pd.read_csv(OUTPUTS_DIR / "eval_llm_metode.csv")
    ex_data = json.loads((OUTPUTS_DIR / "eval_retrieval_examples.json").read_text(encoding="utf-8"))

    # Kloning template resmi (menjaga ukuran kertas US Letter, margin 1 inci, dan seluruh style bawaan)
    doc = docx.Document(str(TEMPLATE_DOCX))
    clear_template_body(doc)
    add_page_number_footer(doc.sections[0])

    # ------------------------------------------------------------ JUDUL & PENULIS
    add_para(
        doc,
        "SISTEM PENCARIAN INFORMASI PENGETAHUAN ISLAMI BERBASIS RETRIEVAL-AUGMENTED GENERATION "
        "MENGGUNAKAN METODE NOMIC-EMBED-TEXT-V2-MOE",
        bold=True,
        size=16.0,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after=8,
        line_spacing=1.18,
        color=(7, 40, 34),
    )

    # Catatan dosen P3 + Template P02-P03:
    # 1 kalimat tanpa enter per penulis, format Nama (NIM), dosen diletakkan sebagai penulis akhir, email dipisah.
    add_para(
        doc,
        "Muhammad Firdaus (164241030), Mahad Madani Rafan (164241065), Jessica Mercy Assa (164241036), "
        "Mirza Nabila Ramadhani Handoko (164241013), Muhammad Nauval Martha Aryasetya (164231064), Maryamah",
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
        size=10.0,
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
        space_after=10,
        line_spacing=1.15,
    )

    # ------------------------------------------------------------ ABSTRACT
    add_section_heading(doc, "Abstract")
    abs_items = [
        (
            "Background: ",
            "Pencarian rujukan hukum Islam secara daring sering terkendala perbedaan kosakata antara pertanyaan masyarakat "
            "yang berbahasa sehari-hari dan istilah fikih baku pada fatwa, terjemahan Al-Qur'an, maupun hadis "
            "(Bashir et al., 2023; Malhas et al., 2022). Di sisi lain, penggunaan model bahasa besar secara langsung tanpa "
            "penelusuran dokumen rujukan berisiko menghasilkan informasi fiktif atau kekeliruan pengutipan dalil pada topik "
            "keagamaan yang sensitif (Atif et al., 2025; Gao et al., 2023b).",
        ),
        (
            "Objective: ",
            "Penelitian ini merancang sistem pencarian informasi dan tanya-jawab pengetahuan Islami AL-MIZAN v2 berbasis "
            "Retrieval-Augmented Generation (RAG) yang beroperasi penuh pada korpus Bahasa Indonesia dengan sumber sitasi terverifikasi.",
        ),
        (
            "Methods: ",
            "Kami mengumpulkan dan menyaring 36.525 dokumen bersih berbahasa Indonesia dari https://islamqa.info/id (5.968 artikel), "
            "Al-Qur'an terjemahan Kementerian Agama RI (6.236 ayat), dan lima kitab hadis berbahasa Indonesia (24.321 hadis). "
            "Sebanyak 12 metode retrieval dari empat kategori diuji terpisah pada ketiga dataset menggunakan metrik Precision@5, Recall@5, "
            "F1-Score@5, MRR@10, nDCG@10, Recall@10, dan latensi, dilanjutkan eksperimen improving Multi-View Weighted Ensemble serta "
            "evaluasi lima Large Language Model (LLM) lokal pada 30 soal parafrase.",
        ),
        (
            "Results: ",
            "Nomic-Embed-v2-MoE meraih peringkat pertama metode tunggal dengan Macro Composite 0,3543 (P@5=0,0842; R@5=0,3677; "
            "F1@5=0,1327; MRR@10=0,3369; Al-Qur'an MRR@10 tertinggi 0,2007; latensi 35,3 ms). Perbaikan Multi-View Ensemble MV1 "
            "(0,45 Nomic-v2 + 0,45 BGE-M3 + 0,10 BM25+) meningkatkan Macro Composite ke 0,3817 (+42,2% dibanding BM25+) dan MRR@10 "
            "Hadis ke 0,0817. Pada generasi jawaban RAG, Gemma 3 4B menjadi LLM terbaik (Composite 0,7299; presisi sitasi 95,99%).",
        ),
        (
            "Conclusion: ",
            "Integrasi Nomic-Embed-v2-MoE dan Gemma 3 4B terbukti paling seimbang antara akurasi lintas dataset, ketepatan sitasi dalil, "
            "dan efisiensi memori GPU lokal, sementara kombinasi Multi-View MV1 efektif mengatasi celah semantik antarkorpus.",
        ),
    ]
    for lead, body in abs_items:
        pa = doc.add_paragraph(style="JISEBI Abstract text")
        pa.paragraph_format.space_before = Pt(0)
        pa.paragraph_format.space_after = Pt(3)
        pa.paragraph_format.line_spacing = 1.15
        set_run_font(pa.add_run(lead), ABSTRACT_FONT, 9.0, bold=True)
        set_run_font(pa.add_run(body), ABSTRACT_FONT, 9.0)

    p_kw = doc.add_paragraph(style="JISEBI Abstract keywords")
    p_kw.paragraph_format.space_before = Pt(2)
    p_kw.paragraph_format.space_after = Pt(8)
    set_run_font(p_kw.add_run("Keywords: "), ABSTRACT_FONT, 8.0, bold=True, italic=True)
    set_run_font(
        p_kw.add_run(
            "Information Retrieval, Retrieval-Augmented Generation, Nomic-Embed-v2-MoE, Multi-View Ensemble, Indonesian Islamic Texts"
        ),
        ABSTRACT_FONT,
        8.0,
        italic=True,
    )

    # ------------------------------------------------------------ INTRODUCTION
    add_section_heading(doc, "Introduction")
    add_para(
        doc,
        "Akses masyarakat muslim terhadap sumber pengetahuan keislaman digital berkembang pesat seiring tersedianya portal "
        "tanya-jawab fatwa daring, mushaf Al-Qur'an digital, serta repositori hadis terbuka (Bashir et al., 2023). Meskipun "
        "informasi keagamaan sudah banyak terdokumentasi di internet, mesin pencari berbasis kecocokan kata harfiah kerap gagal "
        "menemukan rujukan yang tepat. Pada masalah yang lebih spesifik, pertanyaan yang ditulis oleh orang awam umumnya memakai "
        "bahasa percakapan sehari-hari, sedangkan teks ayat Al-Qur'an, terjemahan hadis, maupun penjelasan fatwa di situs rujukan "
        "menggunakan istilah syariat yang baku dan struktur kalimat klasik (Malhas et al., 2022; Malhas et al., 2023).",
    )
    add_para(
        doc,
        "Kemunculan model bahasa besar (Large Language Model / LLM) membuka peluang baru dalam merangkum informasi secara cepat, "
        "tetapi penggunaan LLM secara mandiri tanpa penelusuran sumber rujukan terbukti rawan mengalami halusinasi fakta dan kekeliruan "
        "pengutipan sumber (Fan et al., 2024; Gao et al., 2023b). Pada domain pertanyaan agama yang bersifat sensitif, kesalahan "
        "mengutip nomor ayat atau merangkai dalil palsu menjadi permasalahan kritis yang didokumentasikan oleh Atif et al. (2025), di mana "
        "banyak model generatif tetap memaksakan jawaban ketika konteks rujukan tidak memadai. Pendekatan Retrieval-Augmented Generation (RAG) "
        "menawarkan solusi terukur dengan mengikat proses generasi jawaban LLM ke dokumen hasil penelusuran yang sahih (Lewis et al., 2020; "
        "Barnett et al., 2024).",
    )
    add_para(
        doc,
        "Dalam sejarah riset pencarian informasi, sistem pencarian teks bergeser dari pembobotan frekuensi kata seperti TF-IDF dan "
        "BM25 (Robertson & Zaragoza, 2009) menuju representasi vektor kata dan dokumen terdistribusi seperti Doc2Vec (Le & Mikolov, 2014), "
        "model ekspansi jarang neural seperti SPLADE (Formal et al., 2022), serta bi-encoder dense multibahasa seperti Multilingual-E5 "
        "(Wang et al., 2024) dan BGE-M3 (Chen et al., 2024). Perkembangan mutakhir memperkenalkan arsitektur Mixture-of-Experts pada "
        "embedding teks melalui Nomic-Embed-v2-MoE yang dirancang mempertahankan kualitas semantik lintas bahasa sekaligus menjaga efisiensi "
        "inferensi (Nussbaum & Duderstadt, 2025). Untuk meningkatkan peringkat hasil awal, berbagai penelitian memadukan penggabungan peringkat "
        "Reciprocal Rank Fusion (Cormack et al., 2009) serta pemeringkatan ulang menggunakan Cross-Encoder multibahasa (Bonifacio et al., 2022; "
        "Sawarkar et al., 2024).",
    )
    add_para(
        doc,
        "Berbeda dengan iterasi prototipe sebelumnya yang masih memakai data IslamQA berbahasa Inggris dan terbatas pada dua korpus dalil, "
        "penelitian ini memposisikan diri membangun sistem AL-MIZAN v2 menggunakan korpus penuh 100% berbahasa Indonesia dari tiga dataset "
        "berbeda: tanya-jawab IslamQA edisi Indonesia, Al-Qur'an terjemahan resmi Kementerian Agama RI, serta lima kitab hadis berbahasa Indonesia. "
        "Kami menguji 12 metode retrieval pada ketiga dataset untuk memetakan perilaku unik masing-masing korpus, merancang strategi improving "
        "Multi-View Ensemble berbasis fakta eksperimen, serta membandingkan lima LLM lokal sebagai generator ringkasan bersitasi dalam aplikasi web.",
    )

    # ------------------------------------------------------------ RELATED WORKS
    add_section_heading(doc, "Related Works")
    add_para(
        doc,
        "Literatur sistem pencarian teks modern mengelompokkan teknik retrieval menjadi pendekatan leksikal, sparse neural, dense bi-encoder, "
        "serta hybrid fusion dan reranking (Zhao et al., 2022; Finardi et al., 2024). Metode leksikal seperti TF-IDF dan BM25 bekerja "
        "menggunakan pencocokan token eksak dengan fungsi saturasi panjang dokumen sehingga unggul pada pencarian kata kunci spesifik "
        "(Robertson & Zaragoza, 2009). Ketika berhadapan dengan sinonim dan parafrase, pendekatan awal seperti Doc2Vec berusaha memetakan "
        "paragraf ke ruang vektor kontinu secara unsupervised (Le & Mikolov, 2014), sebelum model transformer seperti SPLADE++ memprediksi "
        "bobot ekspansi istilah di ruang kosakata masked language model guna mempertahankan keunggulan indeks terbalik sekaligus menangkap "
        "padanan kata (Formal et al., 2022).",
    )
    add_para(
        doc,
        "Pada kelompok bi-encoder dense, evaluasi standar lintas tugas MTEB menunjukkan model multibahasa berukuran besar lebih tahan "
        "terhadap pergeseran diksi kueri dibandingkan pencocokan kata langsung (Muennighoff et al., 2023). Multilingual-E5 memanfaatkan "
        "pelatihan kontrastif berjenjang untuk mendukung ratusan bahasa pada vektor 384 dimensi (Wang et al., 2024), sedangkan BGE-M3 "
        "mengintegrasikan sinyal dense, sparse, dan multi-vector melalui distilasi pengetahuan mandiri (Chen et al., 2024; Xiao et al., 2024). "
        "Selanjutnya, Nussbaum et al. (2024) dan Nussbaum & Duderstadt (2025) membuktikan bahwa rute ahli (Mixture-of-Experts) pada "
        "Nomic-Embed-v2-MoE mampu mengungguli bi-encoder padat tradisional pada tugas retrieval multibahasa tanpa mengorbankan memori GPU.",
    )
    add_para(
        doc,
        "Penggabungan sinyal leksikal dan dense lewat Reciprocal Rank Fusion (Cormack et al., 2009) ataupun skema pembobotan hibrida "
        "terbukti menekan risiko kegagalan sistem tunggal saat diterapkan dalam arsitektur RAG (Sawarkar et al., 2024; Mala et al., 2025). "
        "Khusus pada domain pengetahuan Islam, inisiatif Qur'an QA (Malhas et al., 2022; Malhas et al., 2023) serta tugas bersama QIAS 2025 "
        "dan platform Fanar (Abu Ahmad et al., 2025; Abbas et al., 2026) menegaskan bahwa kualitas ekstraksi rujukan ayat serta hadis sangat "
        "bergantung pada karakteristik teks kitab masing-masing. Untuk menjamin keluaran generasi jawaban tidak menyimpang dari dokumen sumber, "
        "penelitian terbaru menyarankan evaluasi terstruktur berbasis faithfulness, ketepatan sitasi, serta kontrol halusinasi untuk model "
        "berukuran kompak (Es et al., 2023; Yu et al., 2024; Liu et al., 2024; Zhu et al., 2025).",
    )

    # ------------------------------------------------------------ METHODS
    add_section_heading(doc, "Methods")
    add_para(
        doc,
        "Bagian ini memaparkan dua komponen utama penelitian, yakni rincian material korpus Bahasa Indonesia beserta penyusunan "
        "ground truth serta metodologi eksperimen end-to-end mulai dari pengumpulan data daring hingga implementasi antarmuka web.",
    )

    # Subbab 1: Material (List Paragraph)
    add_list_subhead(doc, "Material")
    add_para(
        doc,
        "Pada tahap awal riset sebelum revisi sistem, dataset masih memakai korpus berbahasa Inggris. Agar selaras dengan sasaran pengguna "
        "di Indonesia serta konsistensi bahasa antara kueri, dokumen rujukan, dan jawaban LLM, seluruh dataset dalam penelitian ini dibangun "
        "ulang dari sumber Bahasa Indonesia. Korpus terdiri dari tiga jenis data dengan karakteristik teks berbeda: artikel tanya-jawab "
        "IslamQA edisi Indonesia (https://islamqa.info/id), ayat Al-Qur'an terjemahan resmi Kementerian Agama RI, serta koleksi hadis "
        "lima kitab utama berbahasa Indonesia. Rincian jumlah data per kategori pada masing-masing sumber disajikan pada Tabel 1, Tabel 2, "
        "dan Tabel 3.",
    )

    add_table_caption(doc, "Tabel 1. Distribusi Jumlah Dokumen per Kategori pada Korpus IslamQA Indonesia (islamqa.info/id)")
    iq_cats = stats["islamqa"]["category_distribution"]
    t1_rows = [
        [str(i + 1), cat, fmt_int_id(cnt), fmt_id(100.0 * cnt / stats["islamqa"]["clean_documents"], 2) + "%"]
        for i, (cat, cnt) in enumerate(iq_cats.items())
    ]
    t1_rows.append([
        "-",
        "Total Dokumen Bersih (dari 5.970 URL sitemap; 2 dokumen kosong/pendek difilter)",
        fmt_int_id(stats["islamqa"]["clean_documents"]),
        "100,00%",
    ])
    add_styled_table(
        doc,
        ["No", "Kategori Utama IslamQA ID", "Jumlah Dokumen", "Proporsi"],
        t1_rows,
        col_widths=[0.42, 3.88, 1.15, 1.05],
        right_align_cols={0, 2, 3},
        highlight_rows={len(t1_rows) - 1},
        font_size=8.8,
    )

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
        col_widths=[3.85, 1.35, 1.30],
        right_align_cols={1, 2},
        highlight_rows={2},
        font_size=8.8,
    )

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
        col_widths=[2.45, 1.25, 1.45, 1.35],
        right_align_cols={1, 2, 3},
        highlight_rows={len(t3_rows) - 1},
        font_size=8.8,
    )

    gd = stats["hadith"]["grade_distribution"]
    add_para(
        doc,
        f"Secara derajat kesahihan, 24.321 hadis bersih pada Tabel 3 mencakup hadis berstatus Sahih sebanyak {fmt_int_id(gd.get('Sahih', 0))} entri "
        f"(termasuk seluruh kitab Sahih al-Bukhari), Daif {fmt_int_id(gd.get('Daif', 0))} entri, Hasan Sahih {fmt_int_id(gd.get('Hasan Sahih', 0))} entri, "
        f"Hasan {fmt_int_id(gd.get('Hasan', 0))} entri, serta {fmt_int_id(gd.get('Tidak Diketahui', 0))} hadis tanpa keterangan derajat. Total gabungan "
        f"korpus bersih mencapai {fmt_int_id(stats['summary']['total_clean_documents'])} dokumen. Untuk evaluasi terstandar, dibentuk tiga himpunan ground truth: "
        f"(1) 60 soal uji tanya-jawab terstratifikasi lintas kategori (30 judul asli Q01–Q30 dan 30 kueri parafrase berbahasa sehari-hari P01–P30), "
        f"(2) {fmt_int_id(stats['qrels']['quran_pairs'])} pasangan rujukan ayat Al-Qur'an dari {fmt_int_id(stats['qrels']['quran_unique_queries'])} artikel, dan "
        f"(3) {fmt_int_id(stats['qrels']['hadith_pairs_total'])} pasangan sitasi hadis dengan {fmt_int_id(stats['qrels']['hadith_pairs_verified'])} pasangan "
        f"terverifikasi kesesuaian akar kata Sastrawi pada {fmt_int_id(stats['qrels']['hadith_verified_unique_queries'])} artikel (masing-masing disampel terstratifikasi "
        f"300 kueri untuk uji Al-Qur'an dan Hadis).",
    )

    # Subbab 2: Methodology (List Paragraph)
    add_list_subhead(doc, "Methodology")
    add_para(
        doc,
        "Tahapan penelitian dijalankan berurutan mulai dari pengumpulan data di sumber daring hingga implementasi aplikasi web "
        "berbasis RAG sebagaimana diilustrasikan pada Gambar 1.",
    )
    add_figure(
        doc,
        OUTPUTS_DIR / "flowchart_metodologi_v2.png",
        "Gambar 1. Diagram Alur Metodologi Penelitian AL-MIZAN v2 Mulai dari Pengumpulan Data hingga Sistem Web.",
        width_in=6.15,
    )

    add_subhead(doc, "1. Pengumpulan Data, Filtering, dan Preprocessing")
    add_para(
        doc,
        "Pengumpulan data mengekstrak seluruh 5.970 halaman jawaban pada sitemap resmi https://islamqa.info/id melalui skema JSON-LD QAPage "
        "dan breadcrumb kategori. Pada tahap filtering, 2 artikel IslamQA dengan teks kosong/pendek serta 2.404 entri hadis dari "
        "fawazahmed0/hadith-api yang tidak memiliki terjemahan Bahasa Indonesia (berisi string kosong atau teks asing) dibuang, "
        "sedangkan 6.236 ayat Al-Qur'an terjemahan Kemenag RI dari AlQuran Cloud API lolos utuh. Untuk metode leksikal dan embedding "
        "distributional, teks melewati konversi huruf kecil, tokenisasi alfanumerik, pembuangan stopword Indonesia baku, serta "
        "stemming Sastrawi dengan mekanisme cache.",
    )

    add_subhead(doc, "2. Pemodelan 12 Metode Retrieval dan 5 Model LLM Lokal")
    add_para(
        doc,
        "Sebanyak 12 metode retrieval yang terbagi merata dalam empat kategori (tiga metode per kategori) dibangun dan diindeks terpisah "
        "pada korpus IslamQA ID, Al-Qur'an ID, dan Hadis ID: (1) Leksikal/Sparse: TF-IDF Sublinear Cosine, BM25 Okapi, dan BM25+; "
        "(2) Distributional & Neural Sparse: Word2Vec berbobot TF-IDF (200 dimensi), Doc2Vec PV-DBOW (200 dimensi, 25 epoch) yang dilatih langsung "
        "pada korpus Bahasa Indonesia kami, serta Multilingual SPLADE; (3) Dense Bi-Encoder: Multilingual-E5-Small (384 dimensi), "
        "Nomic-Embed-v2-MoE (768 dimensi melalui Ollama), dan BGE-M3 (1.024 dimensi); serta (4) Hybrid Fusion & Reranking: Hybrid RRF setara "
        "(BM25 + dense terbaik, k=60), Weighted 3-Way Hybrid (0,10 BM25+ + 0,20 SPLADE + 0,70 dense terbaik), dan Two-Stage Cross-Encoder Reranking "
        "memakai mmarco-mMiniLMv2-L12-H384-v1 pada Top-50 kandidat. Retriever tunggal terbaik kemudian dipakai memasok konteks Top-3 identik "
        "guna membandingkan lima LLM lokal berbobot 2B–4B parameter lewat Ollama: Gemma 3 4B Instruct (Gemma Team, 2025), Qwen 2.5 3B Instruct "
        "(Qwen Team, 2024), Granite 3.3 2B Instruct (IBM Granite Team, 2024), Phi-3.5 Mini 3.8B Instruct (Abdin et al., 2024), dan Llama 3.2 3B "
        "Instruct (Dubey et al., 2024).",
    )

    add_subhead(doc, "3. Metrik Evaluasi dan Pseudocode Alur Sistem")
    add_para(
        doc,
        "Evaluasi retrieval mengukur Precision@5 (P@5), Recall@5 (R@5), F1-Score@5 (F1@5), MRR@10, nDCG@10, Recall@10, serta latensi kueri (ms). "
        "Skor komposit makro lintas tiga dataset dihitung sebagai 0,40×MRR@10 + 0,30×nDCG@10 + 0,30×Recall@10. Evaluasi LLM mengukur presisi "
        "sitasi ID terhadap daftar konteks yang diberikan, citation rate, rata-rata sitasi halusinasi per soal, context faithfulness, kemiripan "
        "semantik jawaban terhadap jawaban ulama, ROUGE-L F1, dan latensi generasi jawaban. Alur logika pencarian multi-korpus hingga verifikasi "
        "sitasi RAG diringkas dalam Algoritma 1.",
    )
    add_pseudocode_box(
        doc,
        "Algoritma 1. Pipeline AL-MIZAN v2 (Multi-Corpus Retrieval, Improving Ensemble, & Cited RAG)",
        [
            "Input  : Query Bahasa Indonesia q, Tiga Korpus Bersih C = {IslamQA_ID, Quran_ID, Hadith_ID}",
            "Output : Daftar Dokumen Terperingkat D_top, Ringkasan Jawaban A beserta Sitasi Terverifikasi",
            "1: for each corpus c in C do",
            "2:     v_q <- EmbedQuery(q)                              # Nomic-Embed-v2-MoE (atau MV1 Ensemble)",
            "3:     if Mode == 'Single Best' then",
            "4:         S_c <- CosineSimilarity(Index[c], v_q)",
            "5:     else                                              # Mode Improving MV1",
            "6:         S_c <- 0.45*Norm(Nomic(q,c)) + 0.45*Norm(BGEM3(q,c)) + 0.10*Norm(BM25Plus(q,c))",
            "7:     D_top[c] <- TopK(S_c, k=5)",
            "8: Context <- BuildGroundedPrompt(q, Top3(D_top[IslamQA_ID]), Top3(D_top[Quran_ID]), Top3(D_top[Hadith_ID]))",
            "9: ValidIDs <- ExtractSourceIDs(Context)                 # Format: QA-*, QS *, book:number",
            "10: A <- GenerateAnswerLLM(model='gemma3:4b', prompt=Context, temperature=0.1)",
            "11: (CitedValid, Hallucinated) <- VerifyCitations(A, ValidIDs)",
            "12: return D_top, A, CitedValid, Hallucinated",
        ],
    )

    # ------------------------------------------------------------ RESULT
    add_section_heading(doc, "Result")
    add_subhead(doc, "1. Exploratory Data Analysis (EDA)")
    add_para(
        doc,
        "Hasil eksplorasi distribusi kategori dan panjang kata pada 36.525 dokumen bersih ditampilkan pada Gambar 2 dan Tabel 4. Pada korpus "
        "IslamQA ID, kategori Fiqih dan Usul Fiqih mendominasi sebesar 64,91% (3.874 dari 5.968 dokumen), disusul Fiqih Keluarga (533) dan "
        "Akidah (517), sementara topik Politik Islam dan Problematika Sosial berada di bawah 1%. Dari sisi panjang teks, korpus Hadis ID memuat "
        "jumlah kosakata unik terbesar (32.002 token) dengan rata-rata 103,99 kata per hadis akibat keberadaan rangkaian sanad perawi, sedangkan "
        "terjemahan Al-Qur'an ID jauh lebih padat dan ringkas (rata-rata 24,39 kata per ayat dan 6.815 token unik).",
    )
    add_figure(
        doc,
        OUTPUTS_DIR / "eda_corpus_distribution.png",
        "Gambar 2. Distribusi Kategori dan Jumlah Dokumen Bersih pada Ketiga Korpus Bahasa Indonesia.",
        width_in=6.35,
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
        col_widths=[2.20, 0.72, 0.80, 0.78, 0.68, 0.66, 0.66],
        right_align_cols={1, 2, 3, 4, 5, 6},
        font_size=8.6,
    )

    # Subbab 2: Retrieval (Comparison Method Table + 3 Dataset Analysis + Contoh Hasil Benar/Salah TANPA subbab Error Analysis terpisah)
    add_subhead(doc, "2. Evaluasi Retrieval (12 Metode pada 3 Dataset dan Contoh Hasil)")
    add_para(
        doc,
        "Tabel 5 menyajikan hasil perbandingan lengkap seluruh 12 metode retrieval yang dievaluasi pada tiga dataset Bahasa Indonesia "
        "berdasarkan metrik wajib Precision@5 (P@5), Recall@5 (R@5), F1-Score@5 (F1@5), MRR@10, nDCG@10, Recall@10, Composite Score, dan "
        "latensi per kueri. Visualisasi peringkat metode dan sebaran skor MRR@10 khusus per dataset ditunjukkan pada Gambar 3 dan Gambar 4.",
    )

    add_table_caption(doc, "Tabel 5. Comparison Method: Perbandingan Performa 12 Metode Retrieval pada 3 Dataset Bahasa Indonesia", align=WD_ALIGN_PARAGRAPH.CENTER)
    t5_rows = []
    for idx_r, (_, r) in enumerate(ret_df.iterrows(), start=1):
        t5_rows.append([
            str(idx_r),
            f"{r['label']} ({str(r['kategori']).split('. ')[-1]})",
            fmt_id(float(r["macro_p5"])),
            fmt_id(float(r["macro_r5"])),
            fmt_id(float(r["macro_f1_5"])),
            fmt_id(float(r["macro_mrr10"])),
            fmt_id(float(r["macro_ndcg10"])),
            fmt_id(float(r["macro_r10"])),
            fmt_id(float(r["macro_composite"])),
            fmt_id(float(r["avg_latency_ms"]), 1),
        ])
    add_styled_table(
        doc,
        ["No", "Method", "P@5", "R@5", "F1-Score@5", "MRR@10", "nDCG@10", "R@10", "Comp.", "ms"],
        t5_rows,
        col_widths=[0.30, 1.78, 0.54, 0.54, 0.62, 0.56, 0.58, 0.52, 0.58, 0.48],
        right_align_cols={0, 2, 3, 4, 5, 6, 7, 8, 9},
        highlight_rows={0},
        font_size=7.4,
    )
    add_para(
        doc,
        "Catatan metrik: pada himpunan uji IslamQA ID hanya terdapat tepat 1 dokumen ground truth per pertanyaan (|Rel|=1), sehingga nilai "
        "batas atas teoretis Precision@5 adalah 1/5 = 0,2000 dan F1-Score@5 adalah 0,3333 ketika Recall@5 = 1,0000. Oleh karena itu, nilai "
        "P@5 dan F1-Score@5 pada Tabel 5 perlu dibaca berdampingan dengan MRR@10 dan nDCG@10 agar urutan peringkat Top-1 tampak jelas.",
        size=9.5,
        italic=True,
    )

    add_figure(
        doc,
        OUTPUTS_DIR / "eval_retrieval_12metode.png",
        "Gambar 3. Perbandingan Skor Macro MRR@10, nDCG@10, dan Composite Score pada 12 Metode Retrieval.",
        width_in=6.2,
    )
    add_figure(
        doc,
        OUTPUTS_DIR / "eval_retrieval_per_dataset.png",
        "Gambar 4. Perbandingan MRR@10 Tiap Metode pada Masing-Masing Dataset (IslamQA Asli, IslamQA Parafrase, Al-Qur'an ID, Hadis ID).",
        width_in=5.95,
    )

    # Breakdown per dataset (tanpa subbab baru, langsung mengulas temuan per 3 dataset)
    p_ds_intro = add_para(
        doc,
        "Pemisahan evaluasi pada ketiga dataset mengungkap perbedaan perilaku yang kontras akibat karakteristik bahasa masing-masing korpus:",
        space_after=4,
    )
    # Lookup exact per-dataset values for selected methods
    pds = long_df.set_index(["method", "dataset"])
    ds_bullets = [
        (
            "a) Dataset IslamQA ID (Asli vs Parafrase): ",
            f"Pada 30 kueri asli (judul persis), metode leksikal seperti BM25 mencatat P@5={fmt_id(pds.loc[('bm25','islamqa_asli'),'precision_5'])}, "
            f"R@5=1,0000, dan MRR@10={fmt_id(pds.loc[('bm25','islamqa_asli'),'mrr_10'])}. Namun pada 30 kueri parafrase dengan diksi sehari-hari, "
            f"BM25 anjlok ke MRR@10={fmt_id(pds.loc[('bm25','islamqa_parafrase'),'mrr_10'])} dan TF-IDF turun ke "
            f"{fmt_id(pds.loc[('tfidf','islamqa_parafrase'),'mrr_10'])}. Sebaliknya, bi-encoder besar menjaga kinerja tinggi: BGE-M3 mencatat "
            f"MRR@10 parafrase tertinggi ({fmt_id(pds.loc[('bge_m3','islamqa_parafrase'),'mrr_10'])}; P@5={fmt_id(pds.loc[('bge_m3','islamqa_parafrase'),'precision_5'])}; "
            f"R@5={fmt_id(pds.loc[('bge_m3','islamqa_parafrase'),'recall_5'])}) disusul Nomic-Embed-v2-MoE "
            f"(MRR@10={fmt_id(pds.loc[('nomic_v2','islamqa_parafrase'),'mrr_10'])}). Doc2Vec ({fmt_id(pds.loc[('doc2vec','islamqa_parafrase'),'mrr_10'])}) "
            f"dan Multilingual SPLADE ({fmt_id(pds.loc[('splade','islamqa_parafrase'),'mrr_10'])}) menempel BM25+ ({fmt_id(pds.loc[('bm25plus','islamqa_parafrase'),'mrr_10'])}), "
            f"tetapi kalah dari model dense multibahasa.",
        ),
        (
            "b) Dataset Al-Qur'an ID (6.236 Ayat Kemenag RI): ",
            f"Ayat Al-Qur'an rata-rata hanya 24 kata dan banyak memakai bahasa metaforis. Nomic-Embed-v2-MoE unggul jauh di korpus ini dengan "
            f"MRR@10={fmt_id(pds.loc[('nomic_v2','quran'),'mrr_10'])} (P@5={fmt_id(pds.loc[('nomic_v2','quran'),'precision_5'])}; "
            f"R@5={fmt_id(pds.loc[('nomic_v2','quran'),'recall_5'])}; F1@5={fmt_id(pds.loc[('nomic_v2','quran'),'f1_5'])}), mengungguli BGE-M3 "
            f"({fmt_id(pds.loc[('bge_m3','quran'),'mrr_10'])}) dan BM25+ ({fmt_id(pds.loc[('bm25plus','quran'),'mrr_10'])}). Sebaliknya, Doc2Vec "
            f"jatuh ke MRR@10={fmt_id(pds.loc[('doc2vec','quran'),'mrr_10'])} karena vektor paragraf PV-DBOW tidak stabil pada dokumen sangat pendek.",
        ),
        (
            "c) Dataset Hadis ID (24.321 Hadis 5 Kitab): ",
            f"Skor absolut di korpus Hadis menjadi yang tersulit (MRR@10 tunggal terbaik BGE-M3 {fmt_id(pds.loc[('bge_m3','hadith'),'mrr_10'])} "
            f"dan Nomic-v2 {fmt_id(pds.loc[('nomic_v2','hadith'),'mrr_10'])}; P@5 tertinggi BGE-M3 {fmt_id(pds.loc[('bge_m3','hadith'),'precision_5'])}). "
            f"Namun saat digabungkan dengan BM25 melalui Hybrid RRF, MRR@10 Hadis naik menjadi {fmt_id(pds.loc[('hybrid_rrf','hadith'),'mrr_10'])} "
            f"(tertinggi di antara 12 metode awal). Hal ini membuktikan bahwa pada hadis panjang yang berisi rangkaian sanad dan istilah fikih khusus, "
            f"sinyal leksikal eksak membantu menyaring topik sementara representasi dense menangkap maksud pertanyaannya.",
        ),
    ]
    for lead, body in ds_bullets:
        pb = add_para(doc, size=10.5, space_after=4, line_spacing=1.18)
        pb.paragraph_format.left_indent = Inches(0.18)
        set_run_font(pb.add_run(lead), BODY_FONT, 10.5, bold=True)
        set_run_font(pb.add_run(body), BODY_FONT, 10.5)

    add_para(
        doc,
        "Untuk melihat secara konkret perilaku pemeringkatan model di lapangan, Tabel 6 menampilkan 12 contoh hasil pencarian "
        "(6 contoh Benar dan 6 contoh Salah) dari ketiga dataset, lengkap dengan nomor identitas ground truth (GT) dan tiga ID "
        "teratas yang dikembalikan oleh BM25, Doc2Vec, SPLADE, serta Nomic-v2.",
    )

    add_table_caption(doc, "Tabel 6. Contoh Hasil Pencarian Benar dan Salah pada 3 Dataset (ID Ground Truth vs Top-3 Dikembalikan)")
    ex_pick = [
        ("IslamQA ID", "islamqa_parafrase", "P04"),
        ("IslamQA ID", "islamqa_parafrase", "P14"),
        ("IslamQA ID", "islamqa_parafrase", "P01"),
        ("IslamQA ID", "islamqa_parafrase", "P10"),
        ("Al-Qur'an ID", "quran", "390"),
        ("Al-Qur'an ID", "quran", "5538"),
        ("Al-Qur'an ID", "quran", "1050"),
        ("Al-Qur'an ID", "quran", "1245"),
        ("Hadis ID", "hadith", "132420"),
        ("Hadis ID", "hadith", "140208"),
        ("Hadis ID", "hadith", "251"),
        ("Hadis ID", "hadith", "329"),
    ]
    t6_rows = []
    benar_rows = set()
    for r_idx, (ds_lbl, ds_key, qid_target) in enumerate(ex_pick):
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
        nv_rank = item["methods"]["nomic_v2"]["hit_rank"]
        is_ok = bool(nv_rank and nv_rank <= 5)
        status_txt = f"Benar (Rank {nv_rank})" if is_ok else "Salah (GT >5)"
        if is_ok:
            benar_rows.add(r_idx)
        q_short = item["query_text"]
        if len(q_short) > 64:
            q_short = q_short[:61] + "..."
        t6_rows.append([ds_lbl, f"{qid_target}: {q_short}", gt_str, top3_lines, status_txt])

    add_styled_table(
        doc,
        ["Dataset", "ID & Kueri Uji", "ID Ground Truth", "Top-3 ID Dikembalikan (Per Metode)", "Status (Nomic)"],
        t6_rows,
        col_widths=[0.85, 1.85, 0.90, 2.08, 0.82],
        highlight_rows=benar_rows,
        font_size=7.5,
    )

    add_para(
        doc,
        "Analisis linguistik terhadap contoh pada Tabel 6 menyingkap dua mekanisme keberhasilan dan kegagalan utama. Pertama, pada contoh Benar "
        "P04 ('mengganti utang ibadah wajib yang terlewat') dan P14 ('memelihara pahala saum'), kueri pengguna sengaja memakai padanan kata "
        "Indonesia ('utang ibadah', 'saum'), sedangkan judul dokumen target memakai istilah Arab-Indonesia ('qadha shalat' pada QA-72216, "
        "'puasa' pada QA-93723). BM25, Doc2Vec, dan SPLADE meleset seluruhnya ke artikel haji atau berutang harta, sementara Nomic-v2 "
        "berhasil menyamakan makna semantik lintas istilah dan menaruh GT di peringkat 1. Demikian pula pada kueri Al-Qur'an 390/5538 "
        "(menemukan QS 19:60 dan QS 24:31) dan Hadis 132420/140208 (menemukan tirmidhi:1089 dan abudawud:492).",
    )
    add_para(
        doc,
        "Kedua, kegagalan pada contoh Salah berakar pada dua pola bahasa yang berbeda: (1) Near-miss topikal, terlihat pada P10 "
        "('menahan lapar dan dahaga namun melalaikan shalat'), di mana Nomic-v2 mengambil artikel tentang batalnya puasa secara umum (205789) "
        "alih-alih hukum spesifik meninggalkan shalat saat berpuasa (GT 37820); dan (2) Kesenjangan analogi (qiyas) kitab, terlihat pada kueri "
        "Al-Qur'an 1245 ('hukum ru'yat hilal memakai teropong') dan Hadis 329 ('hukum onani'). Di artikel aslinya, ulama mengutip QS 2:185 "
        "(perintah umum berpuasa bila melihat bulan) serta hadis tirmidhi:2777 sebagai qiyas hukum, padahal kata 'teropong' ataupun 'onani' "
        "tidak muncul sama sekali di dalam teks terjemahan ayat ataupun hadis tersebut.",
    )

    # Subbab 3: Evaluasi 5 LLM
    add_subhead(doc, "3. Evaluasi Generasi Jawaban (5 Model LLM Lokal)")
    add_para(
        doc,
        "Lima model LLM lokal diuji menggunakan konteks Top-3 identik dari retriever Nomic-Embed-v2-MoE pada 30 soal uji parafrase. "
        "Pada konteks masukan ini, dokumen target IslamQA berhasil masuk dalam Top-3 konteks pada 19 dari 30 soal. Hasil lengkap evaluasi "
        "generasi dirangkum pada Tabel 7 dan Gambar 5.",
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
        col_widths=[1.16, 0.72, 0.56, 0.56, 0.65, 0.56, 0.56, 0.56, 0.50, 0.67],
        right_align_cols={2, 3, 4, 5, 6, 7, 8, 9},
        highlight_rows={0},
        font_size=7.4,
    )
    add_figure(
        doc,
        OUTPUTS_DIR / "eval_llm_metode.png",
        "Gambar 5. Perbandingan Composite Score, Presisi Sitasi, Faithfulness, dan Latensi 5 Model LLM Lokal.",
        width_in=6.15,
    )
    add_para(
        doc,
        "Tabel 7 memperlihatkan bahwa Gemma 3 4B Instruct unggul konsisten dengan Composite Score 0,7299: seluruh jawabannya (100%) "
        "menyertakan tag sitasi, presisi sitasi mencapai 95,99%, angka halusinasi ID paling rendah di antara model bersitasi aktif "
        "(0,27/soal), serta keselarasan jawaban tertinggi dengan rujukan asli (0,7015) dalam waktu rata-rata 6,34 detik. Qwen 2.5 3B berada "
        "di urutan kedua (0,6833), tetapi paling sering mengarang ID dalil di luar konteks (rata-rata 2,17 ID halusinasi/soal). Sebaliknya, "
        "Llama 3.2 3B paling cepat (3,96 detik), tetapi gagal mematuhi format sitasi (citation rate hanya 23,3%), sedangkan Phi-3.5 Mini 3.8B "
        "paling lambat (12,51 detik/soal) dengan skor Composite 0,5182.",
    )

    # Subbab 4: Implementasi Web Bebas Emoji
    add_subhead(doc, "4. Implementasi Sistem Web AL-MIZAN v2")
    add_para(
        doc,
        "Kombinasi retriever terbaik (Nomic-Embed-v2-MoE) dan LLM terbaik (Gemma 3 4B) diintegrasikan ke antarmuka web FastAPI AL-MIZAN v2 "
        "yang seluruh elemen visualnya menggunakan ikon vektor SVG monokrom tanpa emoji agar tampak bersih dan profesional. Antarmuka "
        "mendukung pencarian bebas lintas 36.525 dokumen, ringkasan RAG streaming dengan tombol sitasi klik-langsung ke kartu dalil terkait, "
        "panel 60 soal uji ground truth, peramban 114 surah Al-Qur'an, 5 kitab hadis, 11 kategori IslamQA ID, serta drawer evaluasi benchmark "
        "12 IR × 5 LLM (Gambar 6 dan Gambar 7).",
    )
    add_figure(
        doc,
        OUTPUTS_DIR / "web_almizan_v2.png",
        "Gambar 6. Halaman Utama AL-MIZAN v2 Tanpa Emoji (Ayat & Hadis Hari Ini Berisi Matan, Kategori Korpus, dan Panel Riset).",
        width_in=4.35,
    )
    add_figure(
        doc,
        OUTPUTS_DIR / "web_almizan_search_v2.png",
        "Gambar 7. Tampilan Hasil Pencarian & Ringkasan AI Streaming dengan Tautan Sitasi Terverifikasi.",
        width_in=3.20,
    )

    # ------------------------------------------------------------ DISCUSSION
    add_section_heading(doc, "Discussion")
    add_subhead(doc, "1. Temuan Eksperimen, Keterbatasan, dan Rujukan Solusi Literatur")
    add_para(
        doc,
        "Hasil eksperimen menunjukkan beberapa kendala teknis yang membuka peluang analisis lanjutan. Pertama, metode leksikal klasik "
        "(BM25 dan BM25+) memang cepat (~8–10 ms) dan unggul pada kueri kata kunci persis, tetapi jatuh ke MRR@10 sekitar 0,23 pada kueri "
        "parafrase. Doc2Vec (PV-DBOW) yang dilatih dari nol pada 36.525 dokumen juga tampil lemah di korpus Al-Qur'an (MRR@10 hanya 0,0379) "
        "karena panjang rata-rata ayat hanya 24 kata, tidak cukup memberi sinyal konteks bagi pelatihan paragraf lokal. Multilingual SPLADE "
        "sebenarnya mampu mengekspansi istilah Indonesia, tetapi karena model dasar opensearch-neural-sparse-encoding-multilingual-v1 tidak "
        "dilatih ulang dengan contoh negatif keras (hard negatives) kosakata syariat, bobot ekspansinya pada Al-Qur'an (0,0554) masih tertinggal "
        "jauh dari dense bi-encoder; temuan ini sejalan dengan kebutuhan fine-tuning distilasi hard-negative pada SPLADE++ oleh Formal et al. (2022).",
    )
    add_para(
        doc,
        "Kedua, kami menemukan kegagalan tak terduga pada Cross-Encoder Rerank menggunakan cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 "
        "(Bonifacio et al., 2022): alih-alih memperbaiki kandidat Top-50 Nomic-v2, skor Macro Composite justru turun dari 0,3543 menjadi 0,2976 "
        "dengan lonjakan latensi 5,5 kali lipat (194,1 ms). Model MiniLM 12-layer terlalu kecil untuk memahami istilah campuran fikih Arab-Indonesia "
        "sebaik arsitektur MoE 768 dimensi. Untuk mengatasi kelemahan reranker tersebut, literatur mutakhir menyarankan penggantian ke reranker "
        "multibahasa berkapasitas besar seperti bge-reranker-v2-m3 dari keluarga C-Pack (Chen et al., 2024; Xiao et al., 2024).",
    )
    add_para(
        doc,
        "Ketiga, rendahnya skor absolut pada Hadis ID (MRR@10 tunggal ~0,06) dan kasus kegagalan analogi qiyas pada Al-Qur'an menunjukkan "
        "bahwa pencocokan langsung pertanyaan awam ke teks kitab pendek memiliki batas semantik alami. Masalah ini dapat diatasi dengan "
        "pendekatan Hypothetical Document Embeddings (HyDE) oleh Gao et al. (2023a) yang meminta LLM merangkai draf penjelasan dalil hipotesis "
        "terlebih dahulu sebelum melakukan pencarian vektor ke Al-Qur'an dan Hadis, maupun pelatihan retriever khusus domain Islam seperti pada "
        "riset QIAS 2025 dan Fanar (Abu Ahmad et al., 2025; Abbas et al., 2026). Pada tahap generasi jawaban, temuan bahwa Qwen 2.5 3B masih "
        "menghasilkan rata-rata 2,17 sitasi halusinasi dan kegagalan abstensi ketika konteks panjang di bagian tengah terlewat (Liu et al., 2024) "
        "dapat dimitigasi dengan kerangka kritik-diri Self-RAG (Asai et al., 2024) serta audit otomatis RAGAS (Es et al., 2023).",
    )

    add_subhead(doc, "2. Improving Berbasis Fakta Eksperimen (Multi-View Weighted Ensemble)")
    add_para(
        doc,
        "Dari data Tabel 5 kami mencatat dua sifat saling melengkapi: (a) BM25 menyumbang sinyal kata kunci konkret di Hadis sehingga Hybrid RRF "
        "meraih MRR@10 Hadis terbaik di antara 12 metode awal (0,0732), tetapi bobot RRF yang setara menyeret turun skor Parafrase Nomic-v2 dari "
        "0,5006 menjadi 0,3530; serta (b) Nomic-v2 unggul mutlak pada Al-Qur'an ID (0,2007), sementara BGE-M3 unggul tertinggi pada Parafrase "
        "IslamQA ID (0,5905). Berpijak pada fakta ini, kami menjalankan perbaikan bertahap: tahap 1 menaikkan bobot dense melalui Weighted 3-Way "
        "(0,10 BM25+ + 0,20 SPLADE + 0,70 Nomic-v2) sehingga Composite naik menjadi 0,3499, lalu tahap 2 merancang Multi-View Weighted Ensemble "
        "(MV1–MV3) yang memadukan Nomic-v2, BGE-M3, dan sinyal kecil BM25+ (Tabel 8 dan Gambar 8).",
    )

    add_table_caption(doc, "Tabel 8. Hasil Ablasi Improving: Leksikal -> RRF Setara -> Weighted 3-Way -> Multi-View Ensemble")
    t8_rows = [
        [
            str(r["config"]),
            fmt_id(float(r["macro_p5"])),
            fmt_id(float(r["macro_r5"])),
            fmt_id(float(r["macro_f1_5"])),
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
        ["Konfigurasi Metode", "P@5", "R@5", "F1@5", "MRR@10", "nDCG@10", "R@10", "Composite"],
        t8_rows,
        col_widths=[2.38, 0.56, 0.56, 0.56, 0.62, 0.62, 0.58, 0.62],
        right_align_cols={1, 2, 3, 4, 5, 6, 7},
        highlight_rows=hl_ab,
        font_size=8.0,
    )
    add_figure(
        doc,
        OUTPUTS_DIR / "eval_improving_comparison.png",
        "Gambar 8. Kenaikan Performa dari Baseline BM25+ hingga Multi-View Weighted Ensemble (MV1).",
        width_in=6.15,
    )
    add_para(
        doc,
        "Tabel 8 membuktikan konfigurasi MV1 (0,45 Nomic-v2 + 0,45 BGE-M3 + 0,10 BM25+) menghasilkan kinerja tertinggi di seluruh penelitian "
        "dengan Macro Composite 0,3817 (P@5=0,0907; R@5=0,3814; F1@5=0,1405; MRR@10=0,3613), atau meningkat +42,2% dari BM25+ dan +7,7% di atas "
        "Nomic-v2 tunggal. Secara khusus, MV1 mendongkrak MRR@10 Hadis dari 0,0599 menjadi 0,0817 dan Parafrase dari 0,5006 menjadi 0,6026, sambil "
        "mempertahankan Al-Qur'an di angka 0,2007. Untuk menjaga pemakaian memori di bawah batas VRAM GPU 6 GB saat dijalankan bersamaan dengan "
        "Gemma 3 4B di web lokal, sistem produksi memuat Nomic-Embed-v2-MoE tunggal lewat Ollama (~35 ms), sedangkan MV1 direkomendasikan bila "
        "dioperasikan pada server dengan VRAM lebih lapang.",
    )

    # ------------------------------------------------------------ CONCLUSION
    add_section_heading(doc, "Conclusion")
    add_para(
        doc,
        "Penelitian ini telah membangun dan menguji sistem AL-MIZAN v2 untuk pencarian informasi serta RAG pengetahuan Islami menggunakan "
        "korpus penuh 36.525 dokumen berbahasa Indonesia (5.968 IslamQA ID, 6.236 ayat Al-Qur'an Kemenag RI, dan 24.321 hadis bersih dari lima "
        "kitab). Berdasarkan pengujian terpisah 12 metode retrieval lintas tiga dataset, Nomic-Embed-v2-MoE menjadi metode tunggal paling seimbang "
        "(Macro Composite 0,3543; P@5=0,0842; F1@5=0,1327; latensi 35,3 ms), unggul jauh di Al-Qur'an ID (MRR@10 0,2007), sementara BGE-M3 tertinggi "
        "pada kueri parafrase (0,5905). Perbaikan melalui Multi-View Weighted Ensemble MV1 mampu mengangkat Macro Composite ke puncak 0,3817 "
        "(MRR@10 Hadis 0,0817; Parafrase 0,6026). Pada tahap generasi jawaban, Gemma 3 4B mengungguli empat LLM lokal lainnya dengan Composite Score "
        "0,7299 dan presisi sitasi 95,99%. Sebagai rencana pengembangan lanjutan (future works), kami menyarankan penambahan kitab hadis seperti "
        "Sahih Muslim ke korpus, penggantian Cross-Encoder MiniLM dengan bge-reranker-v2-m3, penerapan draf kueri hipotesis HyDE untuk menjembatani "
        "kasus analogi dalil pada Al-Qur'an dan Hadis, serta validasi langsung keluaran jawaban bersama pakar fikih.",
    )

    # ------------------------------------------------------------ REFERENCES (>= 30 English APA, <= 5 older than 5 yrs)
    add_section_heading(doc, "References")
    refs: list[tuple[int, str]] = [
        (2026, "Abbas, U., Ouzani, M., Eltabakh, M. Y., Sinan, O., Bhatia, G., Mubarak, H., Hawasly, M., Hashim, M. Q., Darwish, K., & Alam, F. (2026). Fanar: An Arabic-centric multimodal generative AI platform. arXiv:2501.13944."),
        (2024, "Abdin, M., Aneja, J., Awadalla, H., Awadallah, A., Awan, A. A., Bach, N., Bahree, A., Bakhtiari, A., Bao, J., Behl, H., & Zhou, X. (2024). Phi-3 technical report: A highly capable language model locally on your phone. arXiv:2404.14219."),
        (2025, "Abu Ahmad, M., Ballout, M., Abu Ahmad, R., & Bruni, E. (2025). Transformer Tafsir at QIAS 2025 shared task: Hybrid retrieval-augmented generation for Islamic jurisprudence question answering. arXiv:2507.17782."),
        (2024, "Asai, A., Wu, Z., Wang, Y., Sil, A., & Hajishirzi, H. (2024). Self-RAG: Learning to retrieve, generate, and critique through self-reflection. Proceedings of the International Conference on Learning Representations (ICLR 2024)."),
        (2025, "Atif, F., Askarbekuly, N., Darwish, K., & Choudhury, M. (2025). Sacred or synthetic? Evaluating LLM reliability and abstention for religious questions. Proceedings of NAACL-HLT 2025, 4247–4265."),
        (2024, "Barnett, S., Kurniawan, S., Thudumu, S., Brannelly, Z., & Abdelrazek, M. (2024). Seven failure points when engineering a retrieval augmented generation system. Proceedings of CAIN 2024, 194–199."),
        (2023, "Bashir, M. H., Azmi, A. M., Nawaz, H., Zaghouani, W., Diab, M., Al-Fuqaha, A., & Qadir, J. (2023). Arabic natural language processing for Qur'anic research: A systematic review. Artificial Intelligence Review, 56(7), 6801–6854."),
        (2022, "Bonifacio, L., Jeronymo, V., Abonizio, H. Q., Campiotti, I., Fadaee, M., Lotufo, R., & Nogueira, R. (2022). mMARCO: A multilingual version of the MS MARCO passage ranking dataset. arXiv:2108.13897."),
        (2024, "Chen, J., Xiao, S., Zhang, P., Luo, K., Lian, D., & Liu, Z. (2024). M3-Embedding: Multi-linguality, multi-functionality, multi-granularity text embeddings through self-knowledge distillation. arXiv:2402.03216."),
        (2009, "Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. Proceedings of SIGIR 2009, 758–759."),
        (2024, "Dubey, A., Jauhri, A., Pandey, A., Kadian, A., Al-Dahle, A., Letman, A., Mathur, A., Schelten, A., Yang, A., Fan, A., & Zhao, Z. (2024). The Llama 3 herd of models. arXiv:2407.21783."),
        (2023, "Es, S., James, J., Espinosa-Anke, L., & Schockaert, S. (2023). RAGAS: Automated evaluation of retrieval augmented generation. arXiv:2309.15217."),
        (2024, "Fan, W., Ding, Y., Ning, L., Wang, S., Li, H., Yin, D., Chua, T.-S., & Li, Q. (2024). A survey on RAG meeting LLMs: Towards retrieval-augmented large language models. Proceedings of KDD 2024, 6491–6501."),
        (2024, "Finardi, P., Avila, L., Castaldoni, R., Gengo, P., Larcher, C., Piau, M., Costa, P., & Caridá, V. (2024). The chronicles of RAG: The retriever, the chunk and the generator. arXiv:2401.07883."),
        (2022, "Formal, T., Lassance, C., Piwowarski, B., & Clinchant, S. (2022). From distillation to hard negative sampling: Making sparse neural IR models more effective. Proceedings of SIGIR 2022, 2353–2359."),
        (2023, "Gao, L., Ma, X., Lin, J., & Callan, J. (2023a). Precise zero-shot dense retrieval without relevance labels. Proceedings of ACL 2023, 1762–1777."),
        (2023, "Gao, Y., Xiong, Y., Gao, X., Jia, K., Pan, J., Bi, Y., Dai, Y., Sun, J., Wang, M., & Wang, H. (2023b). Retrieval-augmented generation for large language models: A survey. arXiv:2312.10997."),
        (2025, "Gemma Team. (2025). Gemma 3 technical report. Google DeepMind. arXiv:2503.19786."),
        (2024, "IBM Granite Team. (2024). Granite 3.0 language models. IBM Research. Technical Report."),
        (2014, "Le, Q., & Mikolov, T. (2014). Distributed representations of sentences and documents. Proceedings of ICML 2014, 1188–1196."),
        (2020, "Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W.-t., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. Advances in Neural Information Processing Systems (NeurIPS 2020), 33, 9459–9474."),
        (2024, "Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P. (2024). Lost in the middle: How language models use long contexts. Transactions of the Association for Computational Linguistics, 12, 157–173."),
        (2025, "Mala, C. S., Gezici, G., & Giannotti, F. (2025). Hybrid retrieval for hallucination mitigation in large language models: A comparative analysis of dense and sparse retrievers. Journal of Intelligent Information Systems."),
        (2022, "Malhas, R., Mansour, W., & Elsayed, T. (2022). Qur'an QA 2022: Overview of the first Qur'an question answering shared task. Proceedings of OSACT 2022 at LREC, 79–87."),
        (2023, "Malhas, R., Mansour, W., & Elsayed, T. (2023). Qur'an QA 2023 shared task: Overview of passage retrieval and reading comprehension tasks over the Holy Qur'an. Proceedings of ArabicNLP 2023, 690–701."),
        (2023, "Muennighoff, N., Tazi, N., Magne, L., & Reimers, N. (2023). MTEB: Massive text embedding benchmark. Proceedings of EACL 2023, 2014–2037."),
        (2024, "Nussbaum, Z., Morris, J. X., Duderstadt, B., & Mulyar, A. (2024). Nomic Embed: Training a reproducible long context text embedder. arXiv:2402.01613."),
        (2025, "Nussbaum, Z., & Duderstadt, B. (2025). Training sparse mixture of experts text embedding models. arXiv:2502.07972."),
        (2024, "Qwen Team. (2024). Qwen2.5 technical report. Alibaba Cloud. arXiv:2412.15115."),
        (2009, "Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. Foundations and Trends in Information Retrieval, 3(4), 333–389."),
        (2024, "Sawarkar, K., Mangal, A., & Solanki, S. R. (2024). Blended RAG: Improving RAG accuracy with semantic search and hybrid query-based retrievers. Proceedings of IEEE ICSC 2024."),
        (2024, "Wang, L., Yang, N., Huang, X., Yang, L., Majumder, R., & Wei, F. (2024). Multilingual E5 text embeddings: A technical report. arXiv:2402.05672."),
        (2024, "Xiao, S., Liu, Z., Zhang, P., Muennighoff, N., Lian, D., & Nie, J.-Y. (2024). C-Pack: Packed resources for general Chinese embeddings. Proceedings of SIGIR 2024, 641–649."),
        (2024, "Yu, H., Gan, A., Zhang, K., Tong, S., Liu, Q., & Liu, Z. (2024). Evaluation of retrieval-augmented generation: A survey. arXiv:2405.07437."),
        (2022, "Zhao, W. X., Liu, J., Ren, R., & Wen, J.-R. (2022). Dense text retrieval based on pretrained language models: A survey. ACM Transactions on Information Systems, 42(4), 1–60."),
        (2025, "Zhu, Y., Yuan, H., Wang, S., Liu, J., Liu, W., Deng, C., Chen, H., Liu, Z., Dou, Z., & Wen, J.-R. (2025). Large language models for information retrieval: A survey. ACM Transactions on Information Systems."),
    ]

    old_count = sum(1 for yr, _ in refs if yr < 2022)
    assert len(refs) >= 30, f"Jumlah referensi {len(refs)} < 30!"
    assert old_count <= 5, f"Referensi >5 tahun berjumlah {old_count} (>5)!"

    body_paragraphs_text = "\n".join(p.text for p in doc.paragraphs)
    for _, ref_txt in refs:
        lead_key = ref_txt.split(",")[0].split(".")[0].strip()
        assert lead_key in body_paragraphs_text, f"Referensi '{lead_key}' belum disitasi di isi laporan!"
        pr = add_para(doc, ref_txt, size=9.5, align=WD_ALIGN_PARAGRAPH.LEFT, space_after=3.5, line_spacing=1.12)
        pr.paragraph_format.left_indent = Inches(0.32)
        pr.paragraph_format.first_line_indent = Inches(-0.32)

    doc.save(str(OUT_PRIMARY))
    shutil.copy2(OUT_PRIMARY, OUT_LEGACY)
    print(f"[OK] Laporan DOCX resmi tersimpan: {OUT_PRIMARY}")
    print(f"[OK] Salinan legacy tersinkron   : {OUT_LEGACY}")
    print(f"[INFO] Total Referensi: {len(refs)} (lama <2022 = {old_count}, baru 2022-2026 = {len(refs)-old_count})")


if __name__ == "__main__":
    main()
