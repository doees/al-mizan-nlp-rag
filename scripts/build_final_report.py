"""Menyusun Laporan Final (.docx) AL-MIZAN v2 dengan mengikuti 100% tampilan dan struktur
template resmi `Ketentuan/Format UAS FP Paper.docx`:
- Tanpa warna sama sekali pada teks, judul bab, garis, tabel, maupun kotak algoritma (100% hitam-putih).
- Tanpa header dan tanpa footer (persis seperti template resmi).
- Dua garis tipis horizontal hitam hanya di atas `Abstract` dan di bawah `Keywords:` sesuai template.
- Subbab `Methods` memakai penomoran `List Paragraph` bawaan template (`1. Material`, `2. Methodology`).
- Caption tabel di tengah (centered), 10pt regular hitam (`Tabel 1. ...`, termasuk `Tabel 4. Comparison Method`
  dengan kolom `No | Method | P | R | F1-Score`).
- Tabel memakai `Table Grid` hitam-putih murni tanpa warna latar sel.
- `Algoritma 1` menggunakan gaya garis tiga-aturan akademik hitam-putih (tanpa latar warna/abu-abu).
- Seluruh grafik EDA, evaluasi retrieval, ablasi improving, dan evaluasi LLM diambil langsung dari hasil
  eksekusi sel Jupyter Notebook di `notebooks/01..04.ipynb` (`outputs/nb01_*.png`, `nb03_*.png`, `nb04_*.png`),
  serta `Gambar 1` menggunakan flowchart standar ISO hitam-putih (`outputs/flowchart_metodologi_v2.png`).

Output identik:
- Laporan/Kelompok E.docx
- Laporan/Laporan Final FP NLP Group E.docx
"""

from __future__ import annotations

import json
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
BLACK = (0, 0, 0)


# ---------------------------------------------------------------- Helpers XML & Format Hitam-Putih
def clear_template_body_and_headers(doc: docx.Document) -> None:
    """Bersihkan isi placeholder template serta pastikan header dan footer kosong."""
    body = doc._body._body
    for child in list(body):
        if not child.tag.endswith("sectPr"):
            body.remove(child)
    for sec in doc.sections:
        for hf in (sec.header, sec.footer):
            for p in hf.paragraphs:
                p.text = ""


def set_run_font(run, font_name: str, size_pt: float | None = None, bold=False, italic=False):
    run.font.name = font_name
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), font_name)
    if size_pt is not None:
        run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = RGBColor(*BLACK)
    return run


def add_horizontal_rule_paragraph(doc, style: str | None = None, space_before=2.0, space_after=6.0):
    """Garis tipis hitam pembatas Abstract sesuai P04 dan P18 pada Format UAS FP Paper.docx."""
    p = doc.add_paragraph(style=style) if style else doc.add_paragraph()
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="4" w:space="1" w:color="auto"/></w:pBdr>')
    p._p.get_or_add_pPr().append(pBdr)
    return p


def add_para(
    doc,
    text: str = "",
    bold=False,
    italic=False,
    size: float = 11.0,
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    space_after: float = 6.0,
    space_before: float = 0.0,
    line_spacing: float = 1.15,
    font_name: str = BODY_FONT,
    style: str | None = None,
):
    p = doc.add_paragraph(style=style) if style else doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = line_spacing
    if text:
        set_run_font(p.add_run(text), font_name, size, bold=bold, italic=italic)
    return p


def add_section_heading(doc, title: str):
    """Judul bab utama persis seperti Format UAS FP Paper.docx: Normal, 14pt Bold hitam, tanpa garis bawah."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(11)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    set_run_font(p.add_run(title), BODY_FONT, 14.0, bold=True)
    return p


def add_methods_numbered_subhead(doc, title: str):
    """Subbab Methods ('1. Material', '2. Methodology') memakai List Paragraph + numId=2 bawaan template."""
    p = doc.add_paragraph(style="List Paragraph")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True

    pPr = p._p.get_or_add_pPr()
    numPr = parse_xml(f'<w:numPr {nsdecls("w")}><w:ilvl w:val="0"/><w:numId w:val="2"/></w:numPr>')
    tabs = parse_xml(f'<w:tabs {nsdecls("w")}><w:tab w:val="left" w:pos="284"/></w:tabs>')
    ind = parse_xml(f'<w:ind {nsdecls("w")} w:left="0" w:firstLine="0"/>')
    rPr = parse_xml(f'<w:rPr {nsdecls("w")}><w:b/><w:bCs/><w:sz w:val="28"/><w:szCs w:val="28"/></w:rPr>')
    for el in (numPr, tabs, ind, rPr):
        pPr.append(el)

    set_run_font(p.add_run(title), BODY_FONT, 14.0, bold=True)
    return p


def add_subhead(doc, title: str):
    """Subbab tingkat 2 hitam polos (11.5pt Bold)."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    set_run_font(p.add_run(title), BODY_FONT, 11.5, bold=True)
    return p


def set_cell_margins(cell, top=42, bottom=42, left=65, right=65) -> None:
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


def add_table_caption(doc, caption: str):
    """Caption tabel persis mengikuti P35 Format UAS FP Paper.docx: Center, 10pt regular hitam (tidak bold)."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    set_run_font(p.add_run(caption), BODY_FONT, 10.0, bold=False, italic=False)
    return p


def add_bw_table(
    doc,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    right_align_cols: set[int] | None = None,
    center_align_cols: set[int] | None = None,
    bold_cells: set[tuple[int, int]] | None = None,
    bold_rows: set[int] | None = None,
    font_size: float = 9.2,
):
    """Tabel hitam-putih murni memakai style 'Table Grid' tanpa shading/warna latar apa pun."""
    right_align_cols = right_align_cols or set()
    center_align_cols = center_align_cols or set()
    bold_cells = bold_cells or set()
    bold_rows = bold_rows or set()

    table = doc.add_table(rows=1 + len(rows), cols=len(headers), style="Table Grid")
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    hdr_row = table.rows[0]
    repeat_header_row(hdr_row)
    prevent_row_split(hdr_row)
    for c_i, h_text in enumerate(headers):
        cell = hdr_row.cells[c_i]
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
        p.paragraph_format.line_spacing = 1.05
        set_run_font(p.add_run(h_text), BODY_FONT, font_size, bold=True)

    for r_i, row_vals in enumerate(rows):
        row = table.rows[r_i + 1]
        prevent_row_split(row)
        for c_i, val in enumerate(row_vals):
            cell = row.cells[c_i]
            set_cell_margins(cell, top=40, bottom=40, left=65, right=65)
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
            is_b = (r_i in bold_rows) or ((r_i, c_i) in bold_cells)
            set_run_font(p.add_run(str(val)), BODY_FONT, font_size, bold=is_b)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)
    return table


def add_bw_algorithm(doc, title: str, steps: list[tuple[str, str]]):
    """Blok pseudocode akademik hitam-putih murni (gaya 3 garis horizontal LaTeX algorithm, tanpa warna latar)."""
    table = doc.add_table(rows=2, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)

    c0 = table.rows[0].cells[0]
    c0.width = Inches(6.50)
    set_cell_margins(c0, top=45, bottom=45, left=40, right=40)
    prevent_row_split(table.rows[0])
    p0 = c0.paragraphs[0]
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(0)
    set_run_font(p0.add_run(title), BODY_FONT, 9.8, bold=True)

    c1 = table.rows[1].cells[0]
    c1.width = Inches(6.50)
    set_cell_margins(c1, top=50, bottom=55, left=40, right=40)
    prevent_row_split(table.rows[1])
    for idx, (lead_kw, rest_txt) in enumerate(steps):
        p = c1.paragraphs[0] if idx == 0 else c1.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(1.5)
        p.paragraph_format.line_spacing = 1.12
        if lead_kw:
            set_run_font(p.add_run(lead_kw), BODY_FONT, 9.2, bold=True)
        set_run_font(p.add_run(rest_txt), BODY_FONT, 9.2, bold=False)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(5)


def add_figure(doc, img_path: Path, caption: str, width_in: float = 5.8):
    """Gambar dengan caption centered 10pt regular hitam (tanpa italic/warna)."""
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(5)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(7)
    set_run_font(p_cap.add_run(caption), BODY_FONT, 10.0, bold=False, italic=False)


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

    # Pastikan seluruh gambar hasil eksekusi notebook tersedia
    required_imgs = [
        "flowchart_metodologi_v2.png",
        "nb01_komposisi_korpus.png",
        "nb01_distribusi_kategori_islamqa.png",
        "nb01_top25_kata_preprocessing.png",
        "nb01_panjang_kata_kosakata.png",
        "nb03_perbandingan_12metode.png",
        "nb03_ablasi_improving.png",
        "nb04_evaluasi_5llm.png",
        "web_almizan_v2.png",
        "web_almizan_search_v2.png",
    ]
    for fn in required_imgs:
        if not (OUTPUTS_DIR / fn).exists():
            raise FileNotFoundError(f"Gambar output belum tersedia: outputs/{fn}")

    doc = docx.Document(str(TEMPLATE_DOCX))
    clear_template_body_and_headers(doc)

    # ------------------------------------------------------------ JUDUL & PENULIS
    add_para(
        doc,
        "SISTEM PENCARIAN INFORMASI PENGETAHUAN ISLAMI BERBASIS RETRIEVAL-AUGMENTED GENERATION "
        "MENGGUNAKAN METODE NOMIC-EMBED-TEXT-V2-MOE",
        bold=True,
        size=16.0,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after=8,
        line_spacing=1.15,
    )

    add_para(
        doc,
        "Muhammad Firdaus (164241030), Mahad Madani Rafan (164241065), Jessica Mercy Assa (164241036), "
        "Mirza Nabila Ramadhani Handoko (164241013), Muhammad Nauval Martha Aryasetya (164231064), Maryamah",
        bold=False,
        size=11.0,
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
        space_after=4,
        line_spacing=1.15,
    )

    # Garis horizontal atas Abstract sesuai P04 template
    add_horizontal_rule_paragraph(doc, space_before=2, space_after=6)

    # ------------------------------------------------------------ ABSTRACT
    add_section_heading(doc, "Abstract")
    abs_items = [
        (
            "Background: ",
            "Pencarian rujukan hukum Islam secara daring sering terkendala perbedaan kosakata antara pertanyaan masyarakat "
            "yang memakai bahasa sehari-hari dan istilah fikih baku pada fatwa, terjemahan Al-Qur'an, maupun hadis "
            "(Bashir et al., 2023; Malhas et al., 2022). Di sisi lain, pemakaian model bahasa besar secara langsung tanpa "
            "penelusuran dokumen rujukan berisiko menghasilkan informasi fiktif atau kekeliruan pengutipan dalil pada topik "
            "keagamaan yang sensitif (Atif et al., 2025; Gao et al., 2023b).",
        ),
        (
            "Objective: ",
            "Penelitian ini membangun sistem pencarian informasi dan tanya-jawab pengetahuan Islami AL-MIZAN berbasis "
            "Retrieval-Augmented Generation (RAG) pada korpus penuh Bahasa Indonesia dengan sitasi sumber terverifikasi.",
        ),
        (
            "Methods: ",
            "Sebanyak 36.525 dokumen bersih Bahasa Indonesia dikumpulkan dan disaring dari https://islamqa.info/id (5.968 artikel), "
            "Al-Qur'an terjemahan Kementerian Agama RI (6.236 ayat), dan lima kitab hadis Bahasa Indonesia (24.321 hadis). "
            "Dua belas metode retrieval dari empat kategori diuji terpisah pada ketiga dataset menggunakan metrik Precision (P), "
            "Recall (R), F1-Score pada lima hasil teratas (K = 5), MRR@10, nDCG@10, serta latensi, dilanjutkan eksperimen "
            "improving Multi-View Ensemble dan evaluasi lima model Large Language Model (LLM) lokal pada 30 soal parafrase.",
        ),
        (
            "Results: ",
            "Nomic-Embed-v2-MoE meraih peringkat pertama metode tunggal dengan rata-rata makro P = 0,0842, R = 0,3677, "
            "F1-Score = 0,1327, MRR@10 = 0,3369, dan Composite = 0,3543 (MRR@10 Al-Qur'an tertinggi 0,2007; latensi 35,3 ms). "
            "Perbaikan Multi-View Ensemble MV1 (0,45 Nomic-v2 + 0,45 BGE-M3 + 0,10 BM25+) meningkatkan F1-Score ke 0,1405, "
            "Composite ke 0,3817, dan MRR@10 Hadis ke 0,0817. Pada tahap generasi jawaban, Gemma 3 4B menjadi LLM terbaik "
            "(Composite 0,7299; presisi sitasi 95,99%).",
        ),
        (
            "Conclusion: ",
            "Nomic-Embed-v2-MoE dan Gemma 3 4B memberikan keseimbangan paling baik antara ketepatan pencarian lintas dataset, "
            "kepatuhan sitasi dalil, dan kebutuhan memori GPU lokal, sedangkan ensemble MV1 efektif menutup kelemahan metode tunggal.",
        ),
    ]
    for lead, body in abs_items:
        pa = doc.add_paragraph(style="JISEBI Abstract text")
        pa.paragraph_format.space_before = Pt(0)
        pa.paragraph_format.space_after = Pt(3.5)
        pa.paragraph_format.line_spacing = 1.15
        set_run_font(pa.add_run(lead), ABSTRACT_FONT, 9.0, bold=True)
        set_run_font(pa.add_run(body), ABSTRACT_FONT, 9.0)

    p_kw = doc.add_paragraph(style="JISEBI Abstract keywords")
    p_kw.paragraph_format.space_before = Pt(2)
    p_kw.paragraph_format.space_after = Pt(2)
    set_run_font(p_kw.add_run("Keywords: "), ABSTRACT_FONT, 8.0, bold=True, italic=True)
    set_run_font(
        p_kw.add_run(
            "Information Retrieval, Retrieval-Augmented Generation, Nomic-Embed-v2-MoE, Multi-View Ensemble, Indonesian Islamic Texts"
        ),
        ABSTRACT_FONT,
        8.0,
        italic=True,
    )

    # Garis horizontal bawah Keywords sesuai P18 template
    add_horizontal_rule_paragraph(doc, style="JISEBI Abstract keywords", space_before=0, space_after=8)

    # ------------------------------------------------------------ INTRODUCTION
    add_section_heading(doc, "Introduction")
    add_para(
        doc,
        "Akses masyarakat muslim terhadap sumber pengetahuan keislaman daring meningkat seiring tersedianya situs "
        "tanya-jawab fatwa, Al-Qur'an digital, serta repositori hadis terbuka (Bashir et al., 2023). Meskipun "
        "rujukan tersebut terbuka untuk umum, pencarian berbasis kecocokan kata kunci sering gagal mengembalikan "
        "dokumen yang dimaksud. Pada masalah yang lebih khusus, pertanyaan pengguna awam umumnya memakai kosakata "
        "percakapan sehari-hari, sedangkan ayat Al-Qur'an, terjemahan hadis, maupun artikel fatwa sering memakai "
        "istilah fikih serapan Arab dan susunan kalimat yang baku (Malhas et al., 2022; Malhas et al., 2023).",
    )
    add_para(
        doc,
        "Perkembangan Large Language Model (LLM) memudahkan penyusunan ringkasan jawaban otomatis, namun pemakaian "
        "LLM secara mandiri tanpa penelusuran sumber pendukung terbukti rawan menghasilkan halusinasi dan kutipan fiktif "
        "(Fan et al., 2024; Gao et al., 2023b). Pada ranah pertanyaan keagamaan, kesalahan menyebutkan nomor ayat atau "
        "ketidakmampuan model menolak menjawab saat bukti tidak mencukupi merupakan risiko serius sebagaimana dibuktikan "
        "oleh Atif et al. (2025). Kerangka Retrieval-Augmented Generation (RAG) mengatasi masalah tersebut dengan membatasi "
        "LLM agar menjawab hanya berdasarkan dokumen rujukan yang diambil pada tahap pencarian beserta penanda sitasinya "
        "(Lewis et al., 2020; Barnett et al., 2024).",
    )
    add_para(
        doc,
        "Dalam riwayat riset pencarian teks, metode pencocokan kata seperti TF-IDF dan BM25 menjadi fondasi awal karena "
        "cepat dan andal ketika kata query sama dengan dokumen (Robertson & Zaragoza, 2009). Untuk menangani perbedaan kata, "
        "berkembang metode vektor dokumen terdistribusi seperti Doc2Vec (Le & Mikolov, 2014), model ekspansi sparse neural "
        "seperti SPLADE (Formal et al., 2022), hingga bi-encoder dense multibahasa seperti Multilingual-E5 (Wang et al., 2024) "
        "dan BGE-M3 (Chen et al., 2024). Selanjutnya, Nussbaum & Duderstadt (2025) memperkenalkan Nomic-Embed-v2-MoE yang "
        "memakai arsitektur Mixture-of-Experts agar kualitas representasi lintas bahasa tetap tinggi dengan beban komputasi "
        "yang ringan. Di samping metode tunggal, penggabungan daftar peringkat lewat Reciprocal Rank Fusion (Cormack et al., 2009) "
        "dan pengurutan ulang memakai Cross-Encoder multibahasa (Bonifacio et al., 2022; Sawarkar et al., 2024) banyak dipakai "
        "untuk memperbaiki ketepatan hasil teratas.",
    )
    add_para(
        doc,
        "Berbeda dari laporan progres sebelumnya yang masih menggunakan dataset berbahasa Inggris dan baru membandingkan lima "
        "metode dasar, penelitian ini memposisikan diri pada pembangunan sistem pencarian dan RAG keislaman yang sepenuhnya "
        "berbahasa Indonesia pada tiga jenis dataset berbeda: tanya-jawab IslamQA edisi Indonesia, Al-Qur'an terjemahan resmi "
        "Kementerian Agama RI, dan koleksi hadis lima kitab berbahasa Indonesia. Sebanyak 12 metode retrieval dievaluasi pada "
        "ketiga dataset untuk menemukan karakteristik unik tiap korpus, diikuti perancangan metode improving berbasis temuan "
        "percobaan, evaluasi lima LLM lokal, serta penerapan sistem ke dalam aplikasi web AL-MIZAN.",
    )

    # ------------------------------------------------------------ RELATED WORKS
    add_section_heading(doc, "Related Works")
    add_para(
        doc,
        "Teknik pencarian informasi modern dapat dikelompokkan menjadi pencocokan leksikal, representasi sparse neural, "
        "bi-encoder dense, serta penggabungan peringkat dan reranking (Zhao et al., 2022; Finardi et al., 2024). Pada kelompok "
        "leksikal, TF-IDF dan BM25 memberi bobot berdasarkan frekuensi kata serta normalisasi panjang dokumen sehingga sangat "
        "kuat pada kata kunci eksak, tetapi gagal saat pengguna memakai sinonim (Robertson & Zaragoza, 2009). Pendekatan "
        "distributional seperti Doc2Vec mempelajari vektor paragraf secara tanpa pengawasan dari konteks kata lokal "
        "(Le & Mikolov, 2014), sedangkan SPLADE++ memanfaatkan masked language model untuk memprediksi bobot perluasan kata "
        "pada ruang kosakata terbalik (Formal et al., 2022).",
    )
    add_para(
        doc,
        "Pada kelompok dense retrieval, pengujian lintas bahasa MTEB menunjukkan model bi-encoder terlatih jauh lebih tahan "
        "terhadap parafrase dibandingkan metode berbasis kata (Muennighoff et al., 2023). Multilingual-E5 menghasilkan vektor "
        "384 dimensi melalui pelatihan kontrastif multibahasa (Wang et al., 2024), sementara BGE-M3 memadukan representasi "
        "dense, sparse, dan multi-vector pada dimensi 1.024 melalui distilasi mandiri (Chen et al., 2024; Xiao et al., 2024). "
        "Nussbaum et al. (2024) dan Nussbaum & Duderstadt (2025) kemudian merancang Nomic-Embed-v2-MoE yang mengaktifkan "
        "sebagian pakar jaringan saat inferensi sehingga unggul pada pencarian lintas bahasa tanpa memakan memori besar.",
    )
    add_para(
        doc,
        "Penggabungan hasil leksikal dan dense menggunakan Reciprocal Rank Fusion (Cormack et al., 2009) maupun pembobotan "
        "hibrida banyak diterapkan pada sistem RAG untuk menekan kegagalan metode tunggal (Sawarkar et al., 2024; Mala et al., 2025). "
        "Pada teks keislaman, shared task Qur'an QA (Malhas et al., 2022; Malhas et al., 2023) serta QIAS 2025 dan Fanar "
        "(Abu Ahmad et al., 2025; Abbas et al., 2026) menunjukkan bahwa ekstraksi dalil Al-Qur'an dan hadis memerlukan penanganan "
        "khusus karena sifat kutipan tidak selalu harfiah. Selain itu, kualitas generasi jawaban pada model bahasa berukuran kecil "
        "perlu diuji terpisah dari tahap pencarian melalui ukuran kesetiaan konteks (faithfulness), ketepatan sitasi, serta "
        "pembatasan panjang konteks agar informasi di bagian tengah tidak terabaikan (Es et al., 2023; Liu et al., 2024; Yu et al., 2024; Zhu et al., 2025).",
    )

    # ------------------------------------------------------------ METHODS
    add_section_heading(doc, "Methods")
    add_para(
        doc,
        "Bagian ini menguraikan dua bagian utama penelitian, yaitu rincian data korpus Bahasa Indonesia beserta kunci "
        "jawabannya pada subbab Material dan tahapan kerja eksperimen beserta diagram alur pada subbab Methodology.",
    )

    # 1. Material
    add_methods_numbered_subhead(doc, "Material")
    add_para(
        doc,
        "Seluruh dataset pada penelitian ini menggunakan Bahasa Indonesia agar sesuai dengan bahasa pertanyaan pengguna "
        "dan menggantikan dataset Bahasa Inggris pada percobaan awal. Data berasal dari tiga sumber: artikel tanya-jawab "
        "edisi Bahasa Indonesia di https://islamqa.info/id, ayat Al-Qur'an terjemahan resmi Kementerian Agama RI dari "
        "AlQuran Cloud API (id.indonesian), serta lima kitab hadis edisi Bahasa Indonesia dari repositori fawazahmed0/hadith-api "
        "(ind-bukhari, ind-nasai, ind-abudawud, ind-ibnmajah, dan ind-tirmidhi). Jumlah dokumen setiap kategori pada ketiga "
        "dataset dirinci pada Tabel 1, Tabel 2, dan Tabel 3.",
    )

    add_table_caption(doc, "Tabel 1. Jumlah Dokumen per Kategori pada IslamQA Bahasa Indonesia")
    iq_cats = stats["islamqa"]["category_distribution"]
    t1_rows = [
        [str(i + 1), cat, fmt_int_id(cnt), fmt_id(100.0 * cnt / stats["islamqa"]["clean_documents"], 2) + "%"]
        for i, (cat, cnt) in enumerate(iq_cats.items())
    ]
    t1_rows.append([
        "-",
        "Total bersih (dari 5.970 URL sitemap; 2 dokumen kosong/pendek difilter)",
        fmt_int_id(stats["islamqa"]["clean_documents"]),
        "100,00%",
    ])
    add_bw_table(
        doc,
        ["No", "Kategori Utama IslamQA ID", "Jumlah Dokumen", "Proporsi"],
        t1_rows,
        col_widths=[0.45, 3.85, 1.15, 1.05],
        center_align_cols={0},
        right_align_cols={2, 3},
        bold_rows={len(t1_rows) - 1},
        font_size=9.2,
    )

    add_table_caption(doc, "Tabel 2. Jumlah Ayat per Klasifikasi Surah pada Al-Qur'an Bahasa Indonesia")
    q_rev = stats["quran"]["revelation_distribution"]
    t2_rows = [
        ["1", "Makkiyah", fmt_int_id(q_rev.get("Makkiyah", 0)), fmt_id(100.0 * q_rev.get("Makkiyah", 0) / 6236, 2) + "%"],
        ["2", "Madaniyah", fmt_int_id(q_rev.get("Madaniyah", 0)), fmt_id(100.0 * q_rev.get("Madaniyah", 0) / 6236, 2) + "%"],
        ["-", "Total Al-Qur'an ID (114 Surah, 30 Juz, 0 difilter)", "6.236", "100,00%"],
    ]
    add_bw_table(
        doc,
        ["No", "Klasifikasi Surah", "Jumlah Ayat", "Proporsi"],
        t2_rows,
        col_widths=[0.45, 3.85, 1.15, 1.05],
        center_align_cols={0},
        right_align_cols={2, 3},
        bold_rows={2},
        font_size=9.2,
    )

    add_table_caption(doc, "Tabel 3. Jumlah Hadis per Kitab pada Koleksi Hadis Bahasa Indonesia")
    bk_list = stats["hadith"]["book_breakdown"]
    t3_rows = [
        [str(i + 1), b["book_name"], fmt_int_id(b["raw_count"]), fmt_int_id(b["dropped_no_id"]), fmt_int_id(b["clean_count"])]
        for i, b in enumerate(bk_list)
    ]
    t3_rows.append([
        "-",
        "Total 5 Kitab Hadis Bahasa Indonesia",
        fmt_int_id(stats["hadith"]["raw_hadiths"]),
        fmt_int_id(stats["hadith"]["dropped_no_indonesian_or_dup"]),
        fmt_int_id(stats["hadith"]["clean_hadiths"]),
    ])
    add_bw_table(
        doc,
        ["No", "Nama Kitab", "Data Mentah", "Difilter (Tanpa Teks ID)", "Hadis Bersih"],
        t3_rows,
        col_widths=[0.45, 2.25, 1.20, 1.40, 1.20],
        center_align_cols={0},
        right_align_cols={2, 3, 4},
        bold_rows={len(t3_rows) - 1},
        font_size=9.2,
    )

    gd = stats["hadith"]["grade_distribution"]
    add_para(
        doc,
        f"Berdasarkan derajat kesahihan pada notebook 01, 24.321 hadis bersih terdiri atas hadis Sahih sebanyak "
        f"{fmt_int_id(gd.get('Sahih', 0))}, Daif {fmt_int_id(gd.get('Daif', 0))}, Hasan Sahih {fmt_int_id(gd.get('Hasan Sahih', 0))}, "
        f"Hasan {fmt_int_id(gd.get('Hasan', 0))}, dan {fmt_int_id(gd.get('Tidak Diketahui', 0))} tanpa label derajat, sehingga "
        f"keseluruhan korpus berjumlah {fmt_int_id(stats['summary']['total_clean_documents'])} dokumen Bahasa Indonesia. Kunci jawaban "
        f"(ground truth) disusun untuk tiga tugas: (1) 60 soal uji pertanyaan pada qrels_question.csv yang terbagi rata menjadi "
        f"30 soal asli (Q01–Q30, judul asli dokumen) dan 30 soal parafrase (P01–P30, ditulis ulang dengan kata sehari-hari), "
        f"(2) {fmt_int_id(stats['qrels']['quran_pairs'])} pasangan kutipan ayat Al-Qur'an dari {fmt_int_id(stats['qrels']['quran_unique_queries'])} "
        f"artikel IslamQA pada qrels_quran.csv, serta (3) {fmt_int_id(stats['qrels']['hadith_pairs_total'])} pasangan kutipan hadis dengan "
        f"{fmt_int_id(stats['qrels']['hadith_pairs_verified'])} pasangan terverifikasi kecocokan akar kata Sastrawi dari "
        f"{fmt_int_id(stats['qrels']['hadith_verified_unique_queries'])} artikel pada qrels_hadith.csv. Untuk pengujian ayat dan hadis "
        f"diambil sampel acak terstratifikasi masing-masing 300 query dengan seed 42.",
    )

    # 2. Methodology
    add_methods_numbered_subhead(doc, "Methodology")
    add_para(
        doc,
        "Alur kerja penelitian dimulai dari proses pengumpulan data daring, penyaringan teks Bahasa Indonesia, pembentukan "
        "ground truth, pengujian 12 metode retrieval, analisis improving, hingga evaluasi lima model LLM pada sistem RAG "
        "sebagaimana ditunjukkan pada Gambar 1.",
    )
    add_figure(
        doc,
        OUTPUTS_DIR / "flowchart_metodologi_v2.png",
        "Gambar 1. Flowchart penelitian dari pengumpulan data hingga generasi jawaban RAG",
        width_in=4.75,
    )

    add_subhead(doc, "2.1 Pengumpulan Data dan Penyaringan (Filtering)")
    add_para(
        doc,
        "Pengumpulan data IslamQA dilakukan dengan membaca seluruh daftar URL pada sitemap resmi https://islamqa.info/id "
        "sebanyak 5.970 halaman, lalu mengekstrak judul, pertanyaan, jawaban, serta jalur kategori memakai struktur JSON-LD QAPage "
        "dan breadcrumb HTML. Dua halaman yang tidak memuat teks pertanyaan/jawaban memadai dibuang sehingga tersisa 5.968 artikel. "
        "Data Al-Qur'an diambil melalui AlQuran Cloud API untuk teks Arab Uthmani dan terjemahan Kemenag RI (6.236 ayat lengkap "
        "tanpa data kosong). Sementara itu, dari 26.725 nomor hadis mentah pada lima kitab di fawazahmed0/hadith-api, ditemukan "
        "2.404 nomor hadis yang kolom terjemahan Indonesianya kosong, sehingga difilter dan menyisakan 24.321 hadis berbahasa Indonesia. "
        "Pada pencarian IslamQA, teks yang diindeks hanya judul dan pertanyaan (tanpa jawaban) agar model tidak menemukan dokumen "
        "kunci secara curang dari nomor kutipan ayat atau hadis di dalam teks jawaban.",
    )

    add_subhead(doc, "2.2 Preprocessing Bahasa Indonesia dan 12 Metode Retrieval")
    add_para(
        doc,
        "Preprocessing dibedakan menurut cara kerja model. Untuk metode berbasis kata dan model terdistribusi, teks diubah menjadi "
        "huruf kecil, dipecah menjadi token alfanumerik, dibersihkan dari stopword Bahasa Indonesia, lalu dipotong ke kata dasar "
        "menggunakan stemmer Sastrawi. Sebaliknya, model transformer (SPLADE, Dense Bi-Encoder, dan Cross-Encoder) menerima kalimat "
        "asli tanpa pemotongan kata agar struktur konteks tidak rusak. Dua belas metode dari empat kategori dibandingkan pada korpus "
        "dan query yang sama: (1) Leksikal: TF-IDF Sublinear, BM25 Okapi, dan BM25+; (2) Distributional & Neural Sparse: Word2Vec "
        "rata-rata berbobot TF-IDF (200 dimensi), Doc2Vec PV-DBOW (200 dimensi, 25 epoch), serta Multilingual SPLADE; (3) Dense "
        "Bi-Encoder: Multilingual-E5-Small (384 dimensi), Nomic-Embed-v2-MoE (768 dimensi lewat Ollama), dan BGE-M3 (1.024 dimensi); "
        "serta (4) Hybrid & Reranking: Hybrid RRF setara (BM25 + dense terbaik, k = 60), Weighted 3-Way Hybrid (0,10 BM25+ + 0,20 SPLADE "
        "+ 0,70 dense terbaik), dan Cross-Encoder Rerank menggunakan mmarco-mMiniLMv2-L12-H384-v1 pada 50 kandidat teratas.",
    )

    add_subhead(doc, "2.3 Evaluasi Sistem, Improving, dan Generasi Jawaban LLM")
    add_para(
        doc,
        "Kinerja pencarian pada lima hasil teratas (K = 5, sesuai jumlah hasil yang ditampilkan pada aplikasi) diukur menggunakan "
        "Precision (P), Recall (R), dan F1-Score per query yang dirata-ratakan pada tiap tugas, dilengkapi MRR@10, nDCG@10, Recall@10, "
        "serta Composite Score (0,40×MRR@10 + 0,30×nDCG@10 + 0,30×Recall@10). Berdasarkan analisis kelebihan tiap model pada ketiga "
        "dataset, dilakukan tahap improving melalui Multi-View Weighted Ensemble yang memadukan skor terstandar Nomic-v2, BGE-M3, dan "
        "BM25+. Selanjutnya, tiga dokumen teratas per korpus dari retriever tunggal terbaik dikirim ke lima LLM lokal di Ollama, yaitu "
        "Gemma 3 4B (Gemma Team, 2025), Qwen 2.5 3B (Qwen Team, 2024), Granite 3.3 2B (IBM Granite Team, 2024), Phi-3.5 Mini 3.8B "
        "(Abdin et al., 2024), dan Llama 3.2 3B (Dubey et al., 2024) pada 30 soal parafrase untuk diukur ketepatan sitasi, faithfulness, "
        "kemiripan jawaban, ROUGE-L F1, dan latensinya. Urutan langkah kerja sistem diringkas pada Algoritma 1.",
    )
    add_bw_algorithm(
        doc,
        "Algoritma 1. Pencarian Multi-Korpus, Improving Multi-View, dan Generasi Jawaban RAG",
        [
            ("Input: ", "Query Bahasa Indonesia q, korpus C = {islamqa, quran, hadith}, bobot ensemble (α, β, γ) = (0,45; 0,45; 0,10)"),
            ("Output: ", "Lima dokumen teratas tiap korpus D_top, ringkasan jawaban A, dan daftar sitasi terverifikasi V_valid"),
            ("1: ", "for each c in C do"),
            ("2:     ", "if mode == 'single' then"),
            ("3:         ", "skor_c <- CosineSimilarity(IndexNomic[c], EmbedNomic(q))"),
            ("4:     ", "else if mode == 'improving_mv1' then"),
            ("5:         ", "skor_c <- α·MinMax(Nomic(q, c)) + β·MinMax(BGEM3(q, c)) + γ·MinMax(BM25Plus(q, c))"),
            ("6:     ", "D_top[c] <- TopK(skor_c, K = 5)"),
            ("7: ", "konteks <- GabungKonteks(Top3(D_top[islamqa]), Top3(D_top[quran]), Top3(D_top[hadith]))"),
            ("8: ", "id_konteks <- AmbilDaftarID(konteks)"),
            ("9: ", "A <- GenerateLLM(model = 'gemma3:4b', query = q, context = konteks, temperature = 0,1)"),
            ("10: ", "V_valid, V_halusinasi <- PeriksaSitasiRegex(A, id_konteks)"),
            ("11: ", "return D_top, A, V_valid, V_halusinasi"),
        ],
    )

    # ------------------------------------------------------------ RESULT
    add_section_heading(doc, "Result")
    add_subhead(doc, "Exploratory Data Analysis")
    add_para(
        doc,
        "Seluruh analisis eksplorasi dijalankan pada notebooks/01_corpus_groundtruth.ipynb dan menghasilkan keluaran langsung "
        "pada Gambar 2 sampai Gambar 5. Gambar 2 memperlihatkan perbandingan ukuran ketiga korpus bersih yang berjumlah 36.525 dokumen, "
        "di mana Hadis ID menyumbang porsi terbesar (24.321 hadis, dengan Sahih al-Bukhari terbanyak sebesar 6.855 hadis bersih dari "
        "7.554 entri mentah), diikuti Al-Qur'an ID (6.236 ayat) dan IslamQA ID (5.968 tanya-jawab). Jumlah kandidat dokumen yang empat "
        "kali lebih besar pada hadis membuat persaingan antar-dokumen di korpus hadis jauh lebih ketat dibandingkan pencarian ayat.",
    )
    add_figure(
        doc,
        OUTPUTS_DIR / "nb01_komposisi_korpus.png",
        "Gambar 2. Komposisi tiga korpus bersih dan perbandingan hadis mentah terhadap bersih per kitab (output notebook 01)",
        width_in=6.20,
    )
    add_para(
        doc,
        "Sebaran topik pada IslamQA Bahasa Indonesia juga sangat timpang sebagaimana terlihat pada Gambar 3. Kategori Fiqih dan "
        "Usul Fiqih mencakup 3.874 dokumen (64,9%), jauh melampaui Fiqih Keluarga sebanyak 533 dokumen (8,9%), Akidah 517 dokumen "
        "(8,7%), serta Adab, Akhlak dan Pensucian Jiwa 474 dokumen (7,9%), sedangkan Politik Islam hanya 36 dokumen (0,6%) dan "
        "Problematika Kejiwaan dan Sosial 32 dokumen (0,5%). Artinya, pada pertanyaan bertema ibadah dan muamalah, metode retrieval "
        "harus mampu membedakan satu artikel kunci dari ribuan dokumen fikih lain yang memiliki istilah berdekatan.",
    )
    add_figure(
        doc,
        OUTPUTS_DIR / "nb01_distribusi_kategori_islamqa.png",
        "Gambar 3. Distribusi kategori utama pada IslamQA Bahasa Indonesia (output notebook 01)",
        width_in=5.85,
    )
    add_para(
        doc,
        "Pengaruh pembersihan stopword Bahasa Indonesia dan stemming Sastrawi ditunjukkan pada Gambar 4 dan Gambar 5. Sebelum "
        "preprocessing, 25 token yang paling sering muncul pada judul dan pertanyaan IslamQA didominasi kata ganti dan kata hubung "
        "seperti saya, yang, dan, apakah, tidak, di, serta dengan yang tidak membedakan topik dokumen. Setelah pembuangan stopword "
        "dan stemming Sastrawi pada notebook 01, kata yang paling menonjol berubah menjadi kata bermakna keislaman seperti orang, "
        "shalat, hukum, puasa, allah, anak, wanita, istri, haji, nikah, dan zakat, meskipun masih tersisa partikel transliterasi "
        "Arab seperti al, wa, dan alaihi. Secara keseluruhan (Gambar 5), preprocessing memangkas rata-rata panjang token per dokumen "
        "sebesar 58,0% pada IslamQA (dari 69,66 menjadi 29,25 kata), 60,4% pada Al-Qur'an (dari 25,80 menjadi 10,22 kata), dan 47,9% "
        "pada Hadis (dari 106,72 menjadi 55,61 kata), sekaligus menyusutkan ukuran kosakata unik sebesar 39,4% sampai 63,2%.",
    )
    add_figure(
        doc,
        OUTPUTS_DIR / "nb01_top25_kata_preprocessing.png",
        "Gambar 4. Dua puluh lima kata paling sering pada IslamQA ID sebelum dan sesudah preprocessing Sastrawi (output notebook 01)",
        width_in=6.20,
    )
    add_figure(
        doc,
        OUTPUTS_DIR / "nb01_panjang_kata_kosakata.png",
        "Gambar 5. Rata-rata token per dokumen dan ukuran vocabulary sebelum dan sesudah preprocessing (output notebook 01)",
        width_in=5.85,
    )

    # Subbab Retrieval (tanpa memisah Error Analysis menjadi subbab tersendiri sesuai catatan dosen)
    add_subhead(doc, "Evaluasi Retrieval dan Contoh Hasil pada Tiga Dataset")
    add_para(
        doc,
        "Pengujian 12 metode retrieval dijalankan pada notebooks/03_evaluasi_metode.ipynb. Mengikuti format tabel perbandingan wajib, "
        "Tabel 4 menyajikan rata-rata makro Precision (P), Recall (R), dan F1-Score pada lima hasil teratas (K = 5) lintas ketiga "
        "dataset Bahasa Indonesia. Rincian F1-Score (K = 5), MRR@10, serta waktu pencarian rata-rata pada masing-masing dataset "
        "disajikan lebih lanjut pada Tabel 5 dan Gambar 6.",
    )

    # Tabel 4: Exact format dari Format UAS FP Paper.docx (No | Method | P | R | F1-Score)
    add_table_caption(doc, "Tabel 4. Comparison Method")
    best_p = float(ret_df["macro_p5"].max())
    best_r = float(ret_df["macro_r5"].max())
    best_f1 = float(ret_df["macro_f1_5"].max())
    t4_rows = []
    t4_bold_cells: set[tuple[int, int]] = set()
    for i, (_, r) in enumerate(ret_df.iterrows()):
        p_val = float(r["macro_p5"])
        r_val = float(r["macro_r5"])
        f_val = float(r["macro_f1_5"])
        if abs(p_val - best_p) < 1e-6:
            t4_bold_cells.add((i, 2))
        if abs(r_val - best_r) < 1e-6:
            t4_bold_cells.add((i, 3))
        if abs(f_val - best_f1) < 1e-6:
            t4_bold_cells.add((i, 4))
        t4_rows.append([
            str(i + 1),
            f"{r['label']} [{str(r['kategori']).split('. ')[-1]}]",
            fmt_id(p_val),
            fmt_id(r_val),
            fmt_id(f_val),
        ])
    add_bw_table(
        doc,
        ["No", "Method", "P", "R", "F1-Score"],
        t4_rows,
        col_widths=[0.45, 3.35, 0.90, 0.90, 0.90],
        center_align_cols={0},
        right_align_cols={2, 3, 4},
        bold_cells=t4_bold_cells,
        font_size=9.3,
    )

    # Tabel 5: Per-dataset performance across all 3 datasets (catatan dosen: sampaikan performa masing-masing dari 3 dataset)
    add_table_caption(doc, "Tabel 5. Performa 12 Metode Retrieval pada Masing-Masing Dataset Bahasa Indonesia (F1@5 / MRR@10)")
    piv_f1 = long_df.pivot(index="method", columns="dataset", values="f1_5")
    piv_mrr = long_df.pivot(index="method", columns="dataset", values="mrr_10")
    t5_rows = []
    t5_bold: set[tuple[int, int]] = set()
    max_asli = float(piv_mrr["islamqa_asli"].max())
    max_para = float(piv_mrr["islamqa_parafrase"].max())
    max_qr = float(piv_mrr["quran"].max())
    max_hd = float(piv_mrr["hadith"].max())
    max_comp = float(ret_df["macro_composite"].max())

    for i, (_, r) in enumerate(ret_df.iterrows()):
        m = r["method"]
        if abs(float(piv_mrr.loc[m, "islamqa_asli"]) - max_asli) < 1e-6:
            t5_bold.add((i, 2))
        if abs(float(piv_mrr.loc[m, "islamqa_parafrase"]) - max_para) < 1e-6:
            t5_bold.add((i, 3))
        if abs(float(piv_mrr.loc[m, "quran"]) - max_qr) < 1e-6:
            t5_bold.add((i, 4))
        if abs(float(piv_mrr.loc[m, "hadith"]) - max_hd) < 1e-6:
            t5_bold.add((i, 5))
        if abs(float(r["macro_composite"]) - max_comp) < 1e-6:
            t5_bold.add((i, 6))

        short_name = (
            str(r["label"])
            .replace(" (mmarco-MiniLM / nomic_v2)", "")
            .replace(" (BM25 + Nomic-Embed-v2-MoE)", "")
            .replace(" (0.1, 0.2, 0.7)", "")
        )
        t5_rows.append([
            str(i + 1),
            short_name,
            f"{fmt_id(float(piv_f1.loc[m, 'islamqa_asli']), 3)} / {fmt_id(float(piv_mrr.loc[m, 'islamqa_asli']), 3)}",
            f"{fmt_id(float(piv_f1.loc[m, 'islamqa_parafrase']), 3)} / {fmt_id(float(piv_mrr.loc[m, 'islamqa_parafrase']), 3)}",
            f"{fmt_id(float(piv_f1.loc[m, 'quran']), 3)} / {fmt_id(float(piv_mrr.loc[m, 'quran']), 3)}",
            f"{fmt_id(float(piv_f1.loc[m, 'hadith']), 3)} / {fmt_id(float(piv_mrr.loc[m, 'hadith']), 3)}",
            fmt_id(float(r["macro_composite"])),
            fmt_id(float(r["avg_latency_ms"]), 1),
        ])
    add_bw_table(
        doc,
        ["No", "Method", "QA Asli", "QA Parafrase", "Al-Qur'an", "Hadis", "Comp.", "ms"],
        t5_rows,
        col_widths=[0.32, 1.66, 0.88, 0.90, 0.86, 0.86, 0.56, 0.46],
        center_align_cols={0, 2, 3, 4, 5},
        right_align_cols={6, 7},
        bold_cells=t5_bold,
        font_size=8.2,
    )

    add_figure(
        doc,
        OUTPUTS_DIR / "nb03_perbandingan_12metode.png",
        "Gambar 6. Perbandingan skor makro dan MRR@10 tiap dataset pada 12 metode retrieval (output notebook 03)",
        width_in=6.25,
    )

    add_para(
        doc,
        "Berdasarkan Tabel 4, Nomic-Embed-v2-MoE menempati peringkat pertama secara keseluruhan dengan P = 0,0842, R = 0,3677, "
        "F1-Score = 0,1327, serta Composite Score 0,3543 (waktu rata-rata 35,3 ms), unggul tipis di atas BGE-M3 (F1-Score = 0,1313; "
        "Composite = 0,3534). Nilai P dan F1-Score tampak kecil secara angka mutlak karena pada tugas IslamQA setiap soal hanya "
        "memiliki tepat satu dokumen kunci, sehingga batas maksimum teoretis pada K = 5 adalah P = 0,200 dan F1-Score = 0,333 walaupun "
        "dokumen kunci selalu ditemukan di peringkat pertama. Ketika dibedah per dataset pada Tabel 5 dan Gambar 6, ketiga korpus "
        "memperlihatkan pola yang berbeda:",
    )
    add_para(
        doc,
        "Pertama, pada dataset IslamQA ID, seluruh metode mencapai F1-Score 0,311 sampai 0,333 pada 30 soal asli karena kata pada "
        "query sama persis dengan judul dokumen. Akan tetapi pada 30 soal parafrase, metode berbasis kata turun tajam (TF-IDF F1 0,067 "
        "dan MRR 0,124; BM25 F1 0,100 dan MRR 0,233), sedangkan BGE-M3 dan Nomic-v2 bertahan pada F1 0,244 (Recall@5 0,733) dengan "
        "MRR@10 masing-masing 0,590 dan 0,501. Doc2Vec memperoleh F1 parafrase 0,133 dan SPLADE 0,100, sedikit membantu dibanding TF-IDF "
        "tetapi belum sekuat bi-encoder besar. Kedua, pada dataset Al-Qur'an ID, Nomic-Embed-v2-MoE unggul paling mencolok dengan "
        "F1-Score 0,080 dan MRR@10 0,201 (+33% di atas BGE-M3 dan +68% di atas BM25+), sementara Doc2Vec merosot paling bawah (MRR 0,038) "
        "karena teks ayat yang pendek (rata-rata 10,22 kata bersih setelah preprocessing) terlalu singkat bagi pelatihan vektor paragraf "
        "PV-DBOW. Ketiga, pada dataset Hadis ID, angka seluruh metode paling rendah akibat panjangnya teks sanad dan banyaknya kandidat "
        "dokumen (24.321 hadis), namun Hybrid RRF (BM25 + Nomic-v2) justru meraih MRR@10 tertinggi sebesar 0,073, melampaui Nomic-v2 "
        "tunggal (0,060) maupun BM25 tunggal (0,038) karena kecocokan istilah fikih eksak ikut menyaring kandidat hadis.",
    )

    add_para(
        doc,
        "Untuk memeriksa hasil pencarian secara nyata, Tabel 6 memuat 12 contoh hasil dari output notebook 03 yang mencakup contoh "
        "berhasil (Benar) dan gagal (Salah) pada ketiga dataset, lengkap dengan nomor dokumen ground truth serta tiga nomor dokumen "
        "teratas yang dikembalikan oleh BM25, Doc2Vec, SPLADE, dan Nomic-v2.",
    )

    add_table_caption(doc, "Tabel 6. Contoh Hasil Pencarian Benar dan Salah pada Tiga Dataset")
    ex_pick = [
        ("IslamQA", "islamqa_parafrase", "P04"),
        ("IslamQA", "islamqa_parafrase", "P14"),
        ("IslamQA", "islamqa_parafrase", "P01"),
        ("IslamQA", "islamqa_parafrase", "P10"),
        ("Al-Qur'an", "quran", "390"),
        ("Al-Qur'an", "quran", "5538"),
        ("Al-Qur'an", "quran", "1050"),
        ("Al-Qur'an", "quran", "1245"),
        ("Hadis", "hadith", "132420"),
        ("Hadis", "hadith", "140208"),
        ("Hadis", "hadith", "251"),
        ("Hadis", "hadith", "329"),
    ]
    t6_rows = []
    for ds_lbl, ds_key, qid_target in ex_pick:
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
        status_txt = f"Benar (Rank {nv_rank})" if (nv_rank and nv_rank <= 5) else "Salah (>5)"
        q_short = item["query_text"]
        if len(q_short) > 64:
            q_short = q_short[:61] + "..."
        t6_rows.append([ds_lbl, f"{qid_target}: {q_short}", gt_str, top3_lines, status_txt])

    add_bw_table(
        doc,
        ["Dataset", "ID & Query Uji", "Ground Truth", "Top-3 ID Dikembalikan", "Status (Nomic)"],
        t6_rows,
        col_widths=[0.78, 1.88, 0.90, 2.12, 0.82],
        font_size=7.8,
    )

    add_para(
        doc,
        "Contoh pada Tabel 6 memperjelas penyebab keberhasilan dan kesalahan tiap metode. Pada P04 ('mengganti utang ibadah wajib "
        "yang terlewat') dan P14 ('memelihara kesempurnaan dan pahala saum'), kunci jawaban memakai istilah serapan Arab mengqadha "
        "shalat (dokumen 72216) dan puasa (93723), sehingga BM25, Doc2Vec, serta SPLADE terpancing ke dokumen tentang berutang "
        "kurban (41696) atau lupa thawaf haji (85368), sedangkan Nomic-v2 tepat menaruh 72216 dan 93723 di peringkat 1. Pada "
        "Al-Qur'an (query 390 dan 5538) serta Hadis (query 132420), Nomic-v2 juga menempatkan ayat 19:60, 24:31, dan hadis "
        "tirmidhi:1089 di peringkat 1. Sebaliknya, contoh Salah disebabkan oleh dua hal: (1) kemiripan topik dekat (near-miss), "
        "seperti P10 tentang berpuasa tetapi meninggalkan shalat (GT 37820) yang justru dijawab dengan artikel pembatal puasa umum "
        "(205789); serta (2) kutipan berbasis analogi hukum (qiyas), misalnya query 1245 ('hukum menggunakan alat bantu teropong') "
        "dan query 329 ('hukum onani') yang di artikel fatwanya mengutip ayat umum ru'yat bulan Ramadhan (2:185) dan hadis menjaga "
        "pandangan (tirmidhi:2777), padahal kata teropong maupun onani sama sekali tidak tertulis pada terjemahan ayat dan hadis itu.",
    )

    # Subbab Evaluasi LLM & Output Notebook 02 + 04
    add_subhead(doc, "Evaluasi Lima Model LLM Lokal dan Implementasi Sistem")
    add_para(
        doc,
        "Pengujian tahap generasi jawaban dijalankan pada notebooks/02_retrieval_rag.ipynb dan notebooks/04_evaluasi_llm.ipynb "
        "memakai sembilan sumber konteks identik (tiga IslamQA, tiga ayat, tiga hadis) dari Nomic-Embed-v2-MoE pada 30 soal parafrase. "
        "Tabel 7 dan Gambar 7 merangkum hasil kelima model LLM lokal.",
    )

    add_table_caption(doc, "Tabel 7. Hasil Evaluasi Lima Model LLM Lokal pada 30 Soal Parafrase Bahasa Indonesia")
    t7_rows = []
    for i, (_, row) in enumerate(llm_df.iterrows(), start=1):
        t7_rows.append([
            str(i),
            str(row["display_name"]).replace(" Instruct", ""),
            str(row["lab"]),
            fmt_id(float(row["citation_precision"]) * 100, 1) + "%",
            fmt_id(float(row["citation_rate"]) * 100, 1) + "%",
            fmt_id(float(row["hallucinated_citations"]), 2),
            fmt_id(float(row["context_faithfulness"])),
            fmt_id(float(row["answer_similarity"])),
            fmt_id(float(row["rouge_l_f1"])),
            fmt_id(float(row["latency_s"]), 2),
            fmt_id(float(row["composite_score"])),
        ])
    add_bw_table(
        doc,
        ["No", "Model LLM", "Lab", "Presisi", "Cit. Rate", "Halus.", "Faithful", "Ans. Sim", "ROUGE-L", "Detik", "Comp."],
        t7_rows,
        col_widths=[0.30, 1.02, 0.80, 0.56, 0.56, 0.48, 0.58, 0.58, 0.58, 0.46, 0.58],
        center_align_cols={0},
        right_align_cols={3, 4, 5, 6, 7, 8, 9, 10},
        bold_cells={(0, 3), (0, 4), (0, 7), (0, 10)},
        font_size=8.0,
    )

    add_figure(
        doc,
        OUTPUTS_DIR / "nb04_evaluasi_5llm.png",
        "Gambar 7. Perbandingan metrik kualitas dan skor akhir lima model LLM lokal (output notebook 04)",
        width_in=6.15,
    )
    add_para(
        doc,
        "Pada Tabel 7, Gemma 3 4B memperoleh skor tertinggi (Composite 0,7299) karena selalu mencantumkan sitasi sumber pada seluruh "
        "30 soal (citation rate 100,0%) dengan ketepatan ID 96,0% dan rata-rata sitasi karangan hanya 0,27 per soal. Hasil uji langsung "
        "pada notebook 02 untuk soal P04 juga memperlihatkan Gemma 3 4B mengutip tepat empat sumber konteks yang benar ([QA-72216], "
        "[QA-26212], [QA-145105], dan [ibnmajah:1425]) dengan nol sitasi halusinasi. Qwen 2.5 3B berada di posisi kedua (0,6833), tetapi "
        "sering menulis nomor ayat di luar konteks yang diberikan (rata-rata 2,17 sitasi karangan per soal), sedangkan Llama 3.2 3B "
        "paling cepat (3,96 detik) namun mengabaikan aturan penulisan sitasi pada 76,7% soal. Berdasarkan hasil ini, pasangan "
        "Nomic-Embed-v2-MoE dan Gemma 3 4B dipasang pada aplikasi web FastAPI AL-MIZAN (Gambar 8).",
    )
    add_figure(
        doc,
        OUTPUTS_DIR / "web_almizan_search_v2.png",
        "Gambar 8. Tampilan hasil pencarian tiga korpus dan ringkasan RAG bersitasi pada aplikasi web AL-MIZAN",
        width_in=3.15,
    )

    # ------------------------------------------------------------ DISCUSSION
    add_section_heading(doc, "Discussion")
    add_para(
        doc,
        "Percobaan pada 12 metode retrieval dan lima model LLM memperlihatkan beberapa temuan nyata beserta kekurangan yang kami "
        "alami selama pengujian. Pertama, metode leksikal (BM25 dan BM25+) bekerja sangat cepat (8–10 ms) tetapi bergantung penuh "
        "pada kesamaan kata; begitu kata kunci diganti sinonim pada soal parafrase, MRR@10 langsung jatuh dari 0,967 ke 0,233. "
        "Sebaliknya, Doc2Vec PV-DBOW yang kami latih sendiri pada 36.525 dokumen justru memperoleh hasil paling buruk pada Al-Qur'an "
        "(MRR@10 hanya 0,038), karena rata-rata panjang ayat bersih hanya 10,22 token sehingga konteks jendela kata terlalu sempit. "
        "Model Multilingual SPLADE juga belum maksimal pada Al-Qur'an (MRR@10 0,055) karena bobot ekspansi bawaan belum dilatih pada "
        "istilah fikih Bahasa Indonesia; kekurangan ini menurut Formal et al. (2022) dapat diatasi melalui distilasi hard-negative "
        "seperti pada SPLADE++.",
    )
    add_para(
        doc,
        "Kedua, temuan yang cukup mengejutkan muncul saat kami mencoba Cross-Encoder Rerank memakai mmarco-mMiniLMv2-L12-H384-v1 "
        "(Bonifacio et al., 2022) di atas 50 kandidat teratas Nomic-v2. Bukannya naik, skor Composite justru turun dari 0,3543 menjadi "
        "0,2976 (MRR parafrase merosot dari 0,501 ke 0,265) dan waktu pencarian melambat lebih dari lima kali lipat (194,1 ms). "
        "Penyebabnya, model MiniLM 12-layer berukuran kecil tersebut dilatih pada kueri web umum terjemahan MS MARCO sehingga kurang "
        "mengenali padanan kata syariat Indonesia dibanding model MoE 768 dimensi. Kekurangan reranker kecil ini dapat diatasi dengan "
        "memakai cross-encoder multibahasa berkapasitas besar seperti bge-reranker-v2-m3 (Chen et al., 2024; Xiao et al., 2024).",
    )
    add_para(
        doc,
        "Ketiga, rendahnya angka pencarian pada tugas Hadis (MRR@10 tunggal ~0,060) dan gagalnya contoh kutipan analogi qiyas pada "
        "Tabel 6 menunjukkan keterbatasan pencocokan langsung antara kalimat tanya pendek dengan matan hadis yang diawali rantai perawi "
        "panjang. Literatur menyarankan dua solusi untuk masalah ini: Gao et al. (2023a) mengusulkan Hypothetical Document Embeddings "
        "(HyDE) yang membangkitkan draf kalimat jawaban/dalil hipotesis terlebih dahulu sebelum pencarian vektor, sedangkan Abu Ahmad "
        "et al. (2025) dan Abbas et al. (2026) memakai pemisahan teks sanad-matan serta penyesuaian domain fikih. Di sisi LLM, masalah "
        "sitasi karangan pada Qwen 2.5 3B (2,17/soal) dan terlewatnya konteks tengah (Liu et al., 2024) dapat ditekan melalui mekanisme "
        "verifikasi mandiri Self-RAG (Asai et al., 2024) serta pemeriksaan kesetiaan otomatis RAGAS (Es et al., 2023).",
    )
    add_para(
        doc,
        "Berangkat dari temuan faktual pada Tabel 5—bahwa Hybrid RRF setara mampu menaikkan skor Hadis ke 0,073 tetapi bobot BM25 "
        "yang terlalu besar menyeret turun skor parafrase Nomic-v2 dari 0,501 ke 0,353, sementara Nomic-v2 unggul di Al-Qur'an (0,201) "
        "dan BGE-M3 unggul di parafrase IslamQA (0,590)—kami melakukan tahap improving pada notebook 03. Pertama, porsi kata kunci "
        "diperkecil lewat Weighted 3-Way (0,10 BM25+ + 0,20 SPLADE + 0,70 Nomic-v2), lalu kedua bi-encoder terkuat dipadukan bersama "
        "BM25+ melalui Multi-View Weighted Ensemble (MV1 sampai MV3). Hasil lengkap ablasi disajikan pada Tabel 8 dan Gambar 9.",
    )

    add_table_caption(doc, "Tabel 8. Hasil Ablasi Improving Multi-View Ensemble pada Tiga Dataset")
    t8_rows = []
    max_ab_f1 = float(ab_df["macro_f1_5"].max())
    max_ab_mrr = float(ab_df["macro_mrr10"].max())
    max_ab_comp = float(ab_df["macro_composite"].max())
    t8_bold: set[tuple[int, int]] = set()
    for i, (_, r) in enumerate(ab_df.iterrows()):
        if abs(float(r["macro_f1_5"]) - max_ab_f1) < 1e-6:
            t8_bold.add((i, 4))
        if abs(float(r["macro_mrr10"]) - max_ab_mrr) < 1e-6:
            t8_bold.add((i, 5))
        if abs(float(r["macro_composite"]) - max_ab_comp) < 1e-6:
            t8_bold.add((i, 7))
        t8_rows.append([
            str(i + 1),
            str(r["config"]),
            fmt_id(float(r["macro_p5"])),
            fmt_id(float(r["macro_r5"])),
            fmt_id(float(r["macro_f1_5"])),
            fmt_id(float(r["macro_mrr10"])),
            fmt_id(float(r["macro_ndcg10"])),
            fmt_id(float(r["macro_composite"])),
        ])
    add_bw_table(
        doc,
        ["No", "Konfigurasi Metode", "P", "R", "F1-Score", "MRR@10", "nDCG@10", "Composite"],
        t8_rows,
        col_widths=[0.34, 2.50, 0.58, 0.58, 0.62, 0.62, 0.62, 0.64],
        center_align_cols={0},
        right_align_cols={2, 3, 4, 5, 6, 7},
        bold_cells=t8_bold,
        font_size=8.3,
    )

    add_figure(
        doc,
        OUTPUTS_DIR / "nb03_ablasi_improving.png",
        "Gambar 9. Perkembangan skor hasil improving dari baseline BM25+ hingga Multi-View Ensemble (output notebook 03)",
        width_in=5.95,
    )
    add_para(
        doc,
        "Tabel 8 dan Gambar 9 membuktikan bahwa perbaikan berbasis temuan tersebut berhasil melampaui seluruh 12 metode awal. "
        "Konfigurasi MV1 (0,45 Nomic-v2 + 0,45 BGE-M3 + 0,10 BM25+) mencapai Composite tertinggi 0,3817 dan MRR@10 tertinggi 0,3613 "
        "(naik +42,2% dibanding BM25+ dan +7,7% di atas Nomic-v2 tunggal), sekaligus menaikkan MRR@10 Hadis ke 0,0817 dan Parafrase "
        "ke 0,6026. Konfigurasi MV3 (0,50 Nomic-v2 + 0,50 BGE-M3) meraih F1-Score@5 tertinggi sebesar 0,1431 tetapi sedikit di bawah "
        "MV1 pada MRR Hadis karena kehilangan bantuan pencocokan kata BM25+. Pada pemakaian aplikasi web di perangkat lokal dengan "
        "batas VRAM 6 GB bersama Gemma 3 4B, Nomic-Embed-v2-MoE tunggal tetap dipakai agar hemat memori dan responsif (~35 ms), "
        "sementara MV1 menjadi pilihan terbaik apabila tersedia memori GPU yang lebih besar.",
    )

    # ------------------------------------------------------------ CONCLUSION
    add_section_heading(doc, "Conclusion")
    add_para(
        doc,
        "Sistem pencarian informasi dan RAG pengetahuan Islami AL-MIZAN telah berhasil dibangun menggunakan korpus penuh Bahasa "
        "Indonesia berjumlah 36.525 dokumen bersih (5.968 tanya-jawab IslamQA ID, 6.236 ayat Al-Qur'an Kemenag RI, dan 24.321 hadis "
        "lima kitab). Dari perbandingan 12 metode retrieval pada tiga dataset, Nomic-Embed-v2-MoE menjadi metode tunggal terbaik "
        "dengan P = 0,0842, R = 0,3677, F1-Score = 0,1327, MRR@10 = 0,3369, dan Composite = 0,3543, unggul terutama pada pencarian "
        "ayat Al-Qur'an (MRR@10 0,2007), sedangkan BGE-M3 tertinggi pada soal parafrase (0,5905). Penggabungan berbasis temuan melalui "
        "Multi-View Ensemble MV1 (0,45 Nomic-v2 + 0,45 BGE-M3 + 0,10 BM25+) berhasil meningkatkan kinerja lebih lanjut menjadi "
        "Composite 0,3817 dan F1-Score 0,1405. Pada evaluasi generasi jawaban, Gemma 3 4B menjadi model terbaik di antara lima LLM "
        "lokal dengan Composite 0,7299 dan ketepatan sitasi 96,0%.",
    )
    add_para(
        doc,
        "Untuk pengembangan selanjutnya (future works), korpus hadis perlu dilengkapi dengan kitab Sahih Muslim serta pemisahan bagian "
        "sanad dari matan sebelum pengindeksan. Selain itu, tahap pengurutan ulang sebaiknya memakai reranker multibahasa berukuran "
        "besar seperti bge-reranker-v2-m3, tahap pencarian dalil kiasan dapat dipadukan dengan ekspansi query hipotesis HyDE, dan "
        "kualitas jawaban fikih perlu divalidasi secara langsung bersama ahli syariah.",
    )

    # ------------------------------------------------------------ REFERENCES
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

    body_text = "\n".join(p.text for p in doc.paragraphs)
    for _, ref_txt in refs:
        lead_key = ref_txt.split(",")[0].split(".")[0].strip()
        assert lead_key in body_text, f"Referensi '{lead_key}' belum disitasi di isi laporan!"
        pr = add_para(doc, ref_txt, size=9.5, align=WD_ALIGN_PARAGRAPH.LEFT, space_after=3.5, line_spacing=1.12)
        pr.paragraph_format.left_indent = Inches(0.32)
        pr.paragraph_format.first_line_indent = Inches(-0.32)

    doc.save(str(OUT_PRIMARY))
    shutil.copy2(OUT_PRIMARY, OUT_LEGACY)
    print(f"[OK] Laporan DOCX hitam-putih sesuai template tersimpan: {OUT_PRIMARY}")
    print(f"[OK] Salinan legacy tersinkron                         : {OUT_LEGACY}")
    print(f"[INFO] Total Referensi: {len(refs)} (lama <2022 = {old_count}, baru 2022-2026 = {len(refs) - old_count})")


if __name__ == "__main__":
    main()
