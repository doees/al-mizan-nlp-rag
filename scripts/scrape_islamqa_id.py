"""Scraper korpus Bahasa Indonesia dari https://islamqa.info/id (sitemap resmi).

Fitur:
- Mengambil seluruh URL jawaban dari https://islamqa.info/sitemaps/id/answers/1/sitemap.xml
- Request asinkron sopan (httpx.AsyncClient, max 5 koneksi paralel, jitter 0.15-0.35s, retry 3x)
- Checkpointing/resume otomatis melalui data/islamqa_id_raw.jsonl (flush tiap 50 item)
- Filtering transparan & pencatatan statistik ke outputs/data_collection_stats.json
"""

from __future__ import annotations

import asyncio
import html
import json
import random
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx
import pandas as pd
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"

SITEMAP_URL = "https://islamqa.info/sitemaps/id/answers/1/sitemap.xml"
RAW_JSONL_PATH = DATA_DIR / "islamqa_id_raw.jsonl"
FINAL_CSV_PATH = DATA_DIR / "islamqa.csv"
STATS_PATH = OUTPUTS_DIR / "data_collection_stats.json"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36 AlMizanNLPResearch/2.0"
    ),
    "Accept-Language": "id-ID,id;q=0.9,en-US;q=0.8,en;q=0.7",
}

SMART_QUOTES = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u00a0": " ",
})


def clean_text(text: str | None) -> str:
    if not text:
        return ""
    text = html.unescape(str(text)).translate(SMART_QUOTES)
    # Strip any lingering HTML tags just in case JSON-LD contains markup
    if "<" in text and ">" in text:
        text = BeautifulSoup(text, "html.parser").get_text(" ")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def fetch_sitemap_urls() -> list[str]:
    req = urllib.request.Request(SITEMAP_URL, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw_xml = resp.read()
    root = ET.fromstring(raw_xml)
    ns = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    urls = [el.text.strip() for el in root.findall(".//s:loc", ns) if el.text]
    return [u for u in urls if re.search(r"/id/answers/\d+", u)]


def parse_html_page(url: str, page_html: str) -> dict:
    m = re.search(r"/id/answers/(\d+)", url)
    doc_id = m.group(1) if m else url
    soup = BeautifulSoup(page_html, "html.parser")

    judul = ""
    pertanyaan = ""
    jawaban = ""

    for script in soup.find_all("script", type="application/ld+json"):
        raw_json = script.string or script.get_text() or ""
        if not raw_json.strip():
            continue
        try:
            data = json.loads(raw_json)
        except Exception:
            continue
        if isinstance(data, dict) and data.get("@type") == "QAPage":
            main = data.get("mainEntity") or {}
            judul = clean_text(main.get("name", ""))
            pertanyaan = clean_text(main.get("text", ""))
            accepted = main.get("acceptedAnswer") or {}
            if isinstance(accepted, list) and accepted:
                accepted = accepted[0]
            if isinstance(accepted, dict):
                jawaban = clean_text(accepted.get("text", ""))
            break

    # DOM fallback if JSON-LD lacked title or bodies
    if not judul:
        h1 = soup.find("h1")
        if h1:
            judul = clean_text(h1.get_text(" "))

    # Breadcrumbs from <nav> -> <ol> containing /id/categories/topics/
    cat_paths: list[list[str]] = []
    for nav in soup.find_all("nav"):
        for ol in nav.find_all("ol"):
            links = [
                clean_text(a.get_text(" "))
                for a in ol.find_all("a", href=re.compile(r"/id/categories/topics/\d+"))
            ]
            links = [c for c in links if c]
            if links and links not in cat_paths:
                cat_paths.append(links)

    primary_path = cat_paths[0] if cat_paths else []
    if not primary_path:
        fallback_links = [
            clean_text(a.get_text(" "))
            for a in soup.find_all("a", href=re.compile(r"/id/categories/topics/\d+"))
        ]
        fallback_links = [c for c in fallback_links if c]
        if fallback_links:
            primary_path = [fallback_links[0]]

    levels = primary_path[:6] + [""] * max(0, 6 - len(primary_path[:6]))
    kategori, sub_1, sub_2, sub_3, sub_4, sub_5 = levels
    if not kategori:
        kategori = "Lainnya"

    all_top_cats = []
    for p in cat_paths:
        if p and p[0] not in all_top_cats:
            all_top_cats.append(p[0])

    return {
        "doc_id": doc_id,
        "url": url,
        "kategori": kategori,
        "sub_1": sub_1,
        "sub_2": sub_2,
        "sub_3": sub_3,
        "sub_4": sub_4,
        "sub_5": sub_5,
        "all_top_categories": "|".join(all_top_cats) if all_top_cats else kategori,
        "judul": judul,
        "pertanyaan": pertanyaan,
        "jawaban": jawaban,
        "http_status": 200,
        "error": "",
    }


async def fetch_one(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    url: str,
) -> dict:
    m = re.search(r"/id/answers/(\d+)", url)
    doc_id = m.group(1) if m else url
    async with sem:
        last_err = ""
        last_status = 0
        for attempt in range(3):
            await asyncio.sleep(random.uniform(0.15, 0.35))
            try:
                resp = await client.get(url, timeout=25.0, follow_redirects=True)
                last_status = resp.status_code
                if resp.status_code == 200:
                    html_str = resp.text
                    # Detect anti-bot / Cloudflare challenge cleanly without bypassing
                    lower_head = html_str[:2000].lower()
                    if "cf-browser-verification" in lower_head or "just a moment..." in lower_head:
                        return {
                            "doc_id": doc_id,
                            "url": url,
                            "http_status": 403,
                            "error": "captcha_or_challenge",
                        }
                    rec = parse_html_page(url, html_str)
                    return rec
                if resp.status_code in (404, 410):
                    return {
                        "doc_id": doc_id,
                        "url": url,
                        "http_status": resp.status_code,
                        "error": f"http_{resp.status_code}",
                    }
                if resp.status_code == 429 or resp.status_code >= 500:
                    last_err = f"http_{resp.status_code}"
                    await asyncio.sleep((2 ** attempt) * 1.5 + random.uniform(0.2, 0.8))
                    continue
                return {
                    "doc_id": doc_id,
                    "url": url,
                    "http_status": resp.status_code,
                    "error": f"http_{resp.status_code}",
                }
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                await asyncio.sleep((2 ** attempt) * 1.2 + random.uniform(0.2, 0.6))
        return {
            "doc_id": doc_id,
            "url": url,
            "http_status": last_status,
            "error": last_err or "max_retries_exceeded",
        }


async def scrape_all() -> tuple[int, list[dict]]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    urls = fetch_sitemap_urls()
    raw_count = len(urls)
    print(f"[Sitemap] Total URL /id/answers/: {raw_count}")

    existing: dict[str, dict] = {}
    if RAW_JSONL_PATH.exists():
        with open(RAW_JSONL_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    # Only skip if status == 200 (retry transient errors on resume)
                    if rec.get("http_status") == 200 and rec.get("doc_id"):
                        existing[str(rec["doc_id"])] = rec
                except Exception:
                    continue
        print(f"[Resume] Ditemukan {len(existing)} halaman 200 OK dari checkpoint.")

    pending_urls = []
    for u in urls:
        m = re.search(r"/id/answers/(\d+)", u)
        did = m.group(1) if m else u
        if did not in existing:
            pending_urls.append(u)

    print(f"[Queue] Sisa URL yang akan di-scrape: {len(pending_urls)}")
    if not pending_urls:
        return raw_count, list(existing.values())

    sem = asyncio.Semaphore(5)
    t0 = time.time()
    buffer: list[dict] = []
    done_count = 0
    challenge_hits = 0

    limits = httpx.Limits(max_keepalive_connections=10, max_connections=10)
    async with httpx.AsyncClient(headers=HEADERS, limits=limits, http2=False) as client:
        tasks = [asyncio.create_task(fetch_one(client, sem, u)) for u in pending_urls]
        with open(RAW_JSONL_PATH, "a", encoding="utf-8") as out_f:
            for coro in asyncio.as_completed(tasks):
                rec = await coro
                done_count += 1
                if rec.get("error") == "captcha_or_challenge":
                    challenge_hits += 1
                buffer.append(rec)
                if rec.get("http_status") == 200:
                    existing[str(rec["doc_id"])] = rec
                if len(buffer) >= 50:
                    for item in buffer:
                        out_f.write(json.dumps(item, ensure_ascii=False) + "\n")
                    out_f.flush()
                    buffer.clear()
                if done_count % 250 == 0 or done_count == len(pending_urls):
                    elapsed = time.time() - t0
                    rate = done_count / max(elapsed, 0.1)
                    eta_s = (len(pending_urls) - done_count) / max(rate, 0.01)
                    print(
                        f"  Progress: {done_count}/{len(pending_urls)} "
                        f"({rate:.2f} page/s, elapsed={elapsed/60:.1f}m, ETA={eta_s/60:.1f}m) "
                        f"[total_200={len(existing)}]"
                    )
                if challenge_hits >= 10:
                    print("[ABORT] Terdeteksi challenge/anti-bot berulang (>=10). Menghentikan scraper.")
                    break
            if buffer:
                for item in buffer:
                    out_f.write(json.dumps(item, ensure_ascii=False) + "\n")
                out_f.flush()
                buffer.clear()

    # Load final deduplicated raw list including non-200 from raw jsonl for accurate error count
    all_records_by_id: dict[str, dict] = {}
    raw_lines = 0
    with open(RAW_JSONL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw_lines += 1
            try:
                rec = json.loads(line)
                did = str(rec.get("doc_id", ""))
                # Prefer 200 over error if retried
                if did not in all_records_by_id or rec.get("http_status") == 200:
                    all_records_by_id[did] = rec
            except Exception:
                continue
    return raw_count, list(all_records_by_id.values())


def filter_and_save(raw_sitemap_urls: int, records: list[dict]) -> None:
    dropped_http_error = 0
    dropped_duplicates = 0
    dropped_empty_or_short = 0
    seen_ids: set[str] = set()
    clean_rows: list[dict] = []

    for r in records:
        if r.get("http_status") != 200 or r.get("error"):
            dropped_http_error += 1
            continue
        did = str(r.get("doc_id", "")).strip()
        if did in seen_ids:
            dropped_duplicates += 1
            continue
        judul = clean_text(r.get("judul", ""))
        pertanyaan = clean_text(r.get("pertanyaan", ""))
        jawaban = clean_text(r.get("jawaban", ""))
        if len(judul) < 5 or len(jawaban) < 30:
            dropped_empty_or_short += 1
            continue
        seen_ids.add(did)
        clean_rows.append({
            "doc_id": did,
            "url": r.get("url", f"https://islamqa.info/id/answers/{did}"),
            "kategori": r.get("kategori", "Lainnya") or "Lainnya",
            "sub_1": r.get("sub_1", ""),
            "sub_2": r.get("sub_2", ""),
            "sub_3": r.get("sub_3", ""),
            "sub_4": r.get("sub_4", ""),
            "sub_5": r.get("sub_5", ""),
            "judul": judul,
            "pertanyaan": pertanyaan if pertanyaan else judul,
            "jawaban": jawaban,
        })

    # Sort deterministically by numeric doc_id
    clean_rows.sort(key=lambda x: int(x["doc_id"]) if x["doc_id"].isdigit() else 0)
    cols = [
        "doc_id", "url", "kategori", "sub_1", "sub_2", "sub_3", "sub_4", "sub_5",
        "judul", "pertanyaan", "jawaban",
    ]
    df = pd.DataFrame(clean_rows, columns=cols)
    df.to_csv(FINAL_CSV_PATH, index=False, encoding="utf-8")

    # Compute IslamQA stats
    cat_counts = df["kategori"].value_counts().to_dict() if len(df) else {}
    islamqa_stats = {
        "source": "https://islamqa.info/id (sitemap resmi)",
        "raw_sitemap_urls": int(raw_sitemap_urls),
        "fetched_unique_urls": int(len(records)),
        "dropped_http_error": int(dropped_http_error),
        "dropped_duplicates": int(dropped_duplicates),
        "dropped_empty_or_short": int(dropped_empty_or_short),
        "clean_documents": int(len(df)),
        "categories_count": int(len(cat_counts)),
        "category_distribution": {str(k): int(v) for k, v in cat_counts.items()},
    }

    existing_stats = {}
    if STATS_PATH.exists():
        try:
            existing_stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
        except Exception:
            existing_stats = {}
    existing_stats["islamqa"] = islamqa_stats
    STATS_PATH.write_text(json.dumps(existing_stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Ringkasan Scraping & Filtering IslamQA ID ===")
    print(json.dumps(islamqa_stats, ensure_ascii=False, indent=2))
    print(f"Disimpan ke: {FINAL_CSV_PATH} ({len(df)} baris)")


def main() -> None:
    raw_count, records = asyncio.run(scrape_all())
    filter_and_save(raw_count, records)


if __name__ == "__main__":
    main()
