/* AL-MIZAN v2 — Frontend Interaktif (100% Bahasa Indonesia) */

const state = {
  meta: null,
  dailySeed: 0,
  dailyAyahQuery: "Bagaimana keutamaan berdakwah dan menyeru kepada kebaikan dalam Al-Qur'an?",
  activeView: "home",
  activeSearchController: null,
  activeRagController: null,
  sourceDomMap: {},
  quranPage: 1,
  hadithBook: "all",
  hadithGrade: "all",
  hadithPage: 1,
  qaKategori: "all",
  qaPage: 1,
  testQKind: "all",
};

const $ = (id) => document.getElementById(id);

const ICO_CHECK = `<svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:-2px;margin-right:3px;" aria-hidden="true"><polyline points="20 6 9 17 4 12" /></svg>`;
const ICO_AWARD = `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="#155E4B" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:-3px;margin-right:5px;" aria-hidden="true"><circle cx="12" cy="8" r="6" /><path d="M15.477 12.89 17 22l-5-3-5 3 1.523-9.11" /></svg>`;
const ICO_CPU = `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="#0F2C38" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:-3px;margin-right:5px;" aria-hidden="true"><rect x="4" y="4" width="16" height="16" rx="2" /><rect x="9" y="9" width="6" height="6" /><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3" /></svg>`;
const BADGE_BEST = `<span class="badge-winner">Terbaik</span>`;

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function normId(raw) {
  return String(raw || "")
    .replace(/[\s.']/g, "")
    .toLowerCase()
    .replace(/ibnumajah/g, "ibnmajah")
    .replace(/abudaud/g, "abudawud")
    .replace(/tirmidzi/g, "tirmidhi");
}

function fmtNum(n) {
  return Number(n || 0).toLocaleString("id-ID");
}

/* ------------------------------------------------ View & Nav Management */
function switchView(viewName) {
  state.activeView = viewName;
  const views = {
    home: $("viewHome"),
    search: $("viewSearch"),
    quran: $("viewQuran"),
    hadith: $("viewHadith"),
    qa: $("viewQa"),
  };
  Object.entries(views).forEach(([k, el]) => {
    if (el) el.hidden = k !== viewName;
  });

  document.querySelectorAll(".nav-link[data-nav]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.nav === viewName);
  });
  const mobNav = $("mobileNav");
  if (mobNav) mobNav.hidden = true;

  if (viewName === "quran" && !$("quranBrowserContent").innerHTML.trim()) {
    loadQuranBrowse();
  } else if (viewName === "hadith" && !$("hadithBrowserContent").innerHTML.trim()) {
    loadHadithBrowse();
  } else if (viewName === "qa" && !$("qaBrowserContent").innerHTML.trim()) {
    loadQaBrowse();
  }

  if (viewName !== "home") {
    const main = document.querySelector(".main-canvas");
    if (main) main.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

/* ------------------------------------------------ Initialization & Meta */
async function initApp() {
  bindEvents();
  await Promise.all([loadMeta(), loadDaily(0)]);
}

async function loadMeta() {
  try {
    const res = await fetch("/api/meta");
    if (!res.ok) return;
    const meta = await res.json();
    state.meta = meta;

    // Popular chips
    const chipsWrap = $("popularChips");
    if (chipsWrap && Array.isArray(meta.suggestions)) {
      chipsWrap.innerHTML = meta.suggestions
        .map(
          (s) =>
            `<button type="button" class="pop-chip" data-query="${escapeHtml(s.query)}">${escapeHtml(s.label)}</button>`
        )
        .join("");
      chipsWrap.querySelectorAll(".pop-chip").forEach((btn) => {
        btn.addEventListener("click", () => runSearch(btn.dataset.query));
      });
    }

    // Corpus stats footer & Home card 1
    const cs = meta.corpus_stats || {};
    $("statTotalDocs").textContent = fmtNum(cs.total || 36525);
    $("statIslamqa").textContent = fmtNum(cs.islamqa || 5968);
    $("statQuran").textContent = fmtNum(cs.quran || 6236);
    $("statHadith").textContent = fmtNum(cs.hadith || 24321);
    $("corpusCardMeta").textContent = `${fmtNum(cs.total || 36525)} Dokumen Bahasa Indonesia`;
    $("activeRetrieverChip").textContent = meta.best_retriever === "nomic_v2" ? "Nomic-v2" : meta.best_retriever || "Nomic-v2";

    // Ribbon LLM & Retriever
    $("ribbonRetriever").textContent = meta.best_retriever_label || "Nomic-Embed-v2-MoE";
    if (meta.best_llm_label) {
      $("ribbonLlm").textContent = `${meta.best_llm_label} (${meta.best_llm_lab || "Ollama"})`;
      $("ribbonLlmMetric").textContent = meta.best_llm_reason ? meta.best_llm_reason.slice(0, 82) + "..." : "";
    }

    // Category distribution bars in Card 1
    const cats = meta.categories || [];
    const maxCount = cats.length ? cats[0].count : 1;
    const barsHtml = cats
      .slice(0, 5)
      .map((c) => {
        const pct = Math.max(8, Math.round((c.count / maxCount) * 100));
        return `
          <button type="button" class="cat-bar-row" data-cat="${escapeHtml(c.name)}">
            <div class="cat-bar-top">
              <span>${escapeHtml(c.name)}</span>
              <span>${fmtNum(c.count)}</span>
            </div>
            <div class="cat-track"><div class="cat-fill" style="width:${pct}%"></div></div>
          </button>`;
      })
      .join("");
    $("categoryBarsContainer").innerHTML = barsHtml;
    $("categoryBarsContainer").querySelectorAll(".cat-bar-row").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.qaKategori = btn.dataset.cat;
        state.qaPage = 1;
        switchView("qa");
        renderQaCategoryPills();
        loadQaBrowse();
      });
    });

    renderQaCategoryPills();
    renderTestQuestionsModal();
  } catch (err) {
    console.error("Gagal memuat /api/meta:", err);
  }
}

async function loadDaily(seed) {
  try {
    const res = await fetch(`/api/daily?seed=${seed}`);
    if (!res.ok) return;
    const data = await res.json();
    if (data.ayah) {
      $("dailyAyahAr").textContent = data.ayah.text_ar || "";
      $("dailyAyahId").textContent = `"${data.ayah.text_id || ""}"`;
      $("dailyAyahRef").textContent = `— (QS. ${data.ayah.surah_name} ${data.ayah.surah}:${data.ayah.ayah})`;
      state.dailyAyahQuery = `Penjelasan tentang ${data.ayah.text_id.split(" ").slice(0, 12).join(" ")}`;
    }
    if (data.hadith) {
      const hAr = data.hadith.matan_ar || (data.hadith.text_ar || "").slice(0, 125);
      const hId = data.hadith.matan_id || data.hadith.text_id || "";
      $("dailyHadithAr").textContent = hAr;
      $("dailyHadithId").textContent = `"${hId}"`;
      $("dailyHadithRef").textContent = `(${data.hadith.book_name} • No. ${data.hadith.number}${data.hadith.grade ? " • " + data.hadith.grade : ""})`;
    }
  } catch (err) {
    console.error("Gagal memuat /api/daily:", err);
  }
}

/* ------------------------------------------------ Search & Streaming RAG */
async function runSearch(queryText) {
  const query = String(queryText || "").trim();
  if (!query) return;

  $("searchInput").value = query;
  switchView("search");

  if (state.activeSearchController) state.activeSearchController.abort();
  if (state.activeRagController) state.activeRagController.abort();
  state.activeSearchController = new AbortController();
  state.activeRagController = new AbortController();
  state.sourceDomMap = {};

  $("searchMetaPills").innerHTML = `<span class="meta-pill">Menelusuri 36.525 dokumen...</span>`;
  $("gtBanner").hidden = true;
  $("ragStatusPill").textContent = "Menelusuri sumber...";
  $("ragSubtitle").textContent = `Mencari ayat Al-Qur'an, Hadis, dan Tanya-Jawab untuk: "${query}"`;
  $("ragBody").textContent = "Sedang mengambil sumber relevan...";
  $("ragFooter").hidden = true;
  $("quranResultsList").innerHTML = `<div class="empty-state">Memuat ayat relevan...</div>`;
  $("hadithResultsList").innerHTML = `<div class="empty-state">Memuat hadis relevan...</div>`;
  $("qaResultsList").innerHTML = `<div class="empty-state">Memuat tanya-jawab serupa...</div>`;

  try {
    const res = await fetch("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, k_quran: 5, k_hadith: 5, k_questions: 5 }),
      signal: state.activeSearchController.signal,
    });
    if (!res.ok) {
      const errJson = await res.json().catch(() => ({}));
      throw new Error(errJson.detail || `HTTP ${res.status}`);
    }
    const data = await res.json();
    renderSearchResults(data);
    streamRagSummary(query, data.cache_key, data.llm_label);
  } catch (err) {
    if (err.name === "AbortError") return;
    $("ragStatusPill").textContent = "Gagal";
    $("ragBody").innerHTML = `<span style="color:#b91c1c">Gagal mencari: ${escapeHtml(err.message)}</span>`;
  }
}

function renderSearchResults(data) {
  const quran = data.quran || [];
  const hadith = data.hadith || [];
  const questions = data.questions || [];

  $("searchMetaPills").innerHTML = `
    <span class="meta-pill">Retriever: ${escapeHtml(data.retriever_label || data.retriever)}</span>
    <span class="meta-pill">Waktu Cari: ${escapeHtml(data.elapsed_ms)} ms</span>
    <span class="meta-pill">${quran.length} Ayat • ${hadith.length} Hadis • ${questions.length} Tanya-Jawab</span>
  `;

  $("tabBtnDalil").textContent = `Al-Qur'an & Hadis (${quran.length + hadith.length})`;
  $("tabBtnQa").textContent = `Tanya-Jawab Serupa (${questions.length})`;

  // Ground truth banner if query matches test set
  if (data.ground_truth) {
    const gt = data.ground_truth;
    const iqMrr = gt.islamqa ? gt.islamqa.MRR.toFixed(2) : "-";
    const qrHit = gt.quran ? ` • Ayat MRR: ${gt.quran.MRR.toFixed(2)}` : "";
    const hdHit = gt.hadith ? ` • Hadis MRR: ${gt.hadith.MRR.toFixed(2)}` : "";
    $("gtBanner").hidden = false;
    $("gtBanner").innerHTML = `
      <strong>${ICO_CHECK}Terdeteksi Soal Ground Truth (${escapeHtml(gt.source)}):</strong>
      Target utama <code>QA-${escapeHtml(gt.doc_id)}</code> • QA MRR: <strong>${iqMrr}</strong>${qrHit}${hdHit}
    `;
  }

  // Render Quran
  $("quranResultsList").innerHTML = quran.length
    ? quran
        .map((item, idx) => {
          const domId = `src-quran-${idx}`;
          state.sourceDomMap[normId(item.source_id)] = { domId, tab: "dalil" };
          return `
            <article class="source-card" id="${domId}">
              <div class="card-meta-row">
                <div class="tag-group">
                  <span class="src-id-pill">${escapeHtml(item.source_id)}</span>
                  <span class="tag-pill">${escapeHtml(item.surah_name)} • ${escapeHtml(item.revelation_type || "Al-Qur'an")} • Juz ${item.juz || "-"}</span>
                </div>
                <span class="sim-pill">${item.similarity_pct}% (${escapeHtml(item.relevance_label)})</span>
              </div>
              <p class="card-arabic" dir="rtl">${escapeHtml(item.text_ar)}</p>
              <p class="card-body-id">${escapeHtml(item.text_id)}</p>
            </article>`;
        })
        .join("")
    : `<div class="empty-state">Tidak ditemukan ayat terkait.</div>`;

  // Render Hadith
  $("hadithResultsList").innerHTML = hadith.length
    ? hadith
        .map((item, idx) => {
          const domId = `src-hadith-${idx}`;
          state.sourceDomMap[normId(item.source_id)] = { domId, tab: "dalil" };
          const gradeClass = item.grade && item.grade.toLowerCase().includes("sahih") ? "tag-pill tag-sahih" : "tag-pill";
          return `
            <article class="source-card" id="${domId}">
              <div class="card-meta-row">
                <div class="tag-group">
                  <span class="src-id-pill">${escapeHtml(item.source_id)}</span>
                  <span class="tag-pill">${escapeHtml(item.book_name)} No. ${item.number}</span>
                  ${item.grade ? `<span class="${gradeClass}">${escapeHtml(item.grade)}</span>` : ""}
                </div>
                <span class="sim-pill">${item.similarity_pct}%</span>
              </div>
              ${item.text_ar ? `<p class="card-arabic" dir="rtl">${escapeHtml(item.text_ar.slice(0, 260))}${item.text_ar.length > 260 ? "..." : ""}</p>` : ""}
              <p class="card-body-id">${escapeHtml(item.text_id)}</p>
            </article>`;
        })
        .join("")
    : `<div class="empty-state">Tidak ditemukan hadis terkait.</div>`;

  // Render IslamQA Questions
  $("qaResultsList").innerHTML = questions.length
    ? questions
        .map((item, idx) => {
          const domId = `src-qa-${idx}`;
          state.sourceDomMap[normId(item.source_id)] = { domId, tab: "qa" };
          const isLong = item.jawaban.length > 420;
          const preview = isLong ? item.jawaban.slice(0, 420) + "..." : item.jawaban;
          return `
            <article class="source-card" id="${domId}">
              <div class="card-meta-row">
                <div class="tag-group">
                  <span class="src-id-pill">${escapeHtml(item.source_id)}</span>
                  <span class="tag-pill">${escapeHtml(item.kategori)}${item.subkategori ? " › " + escapeHtml(item.subkategori) : ""}</span>
                </div>
                <span class="sim-pill">${item.similarity_pct}% (${escapeHtml(item.relevance_label)})</span>
              </div>
              <h3 class="qa-card-title">${escapeHtml(item.judul)}</h3>
              <div class="qa-card-q"><strong>Pertanyaan:</strong> ${escapeHtml(item.pertanyaan)}</div>
              <div class="qa-answer-box" id="qa-ans-${idx}" data-full="${escapeHtml(item.jawaban)}" data-preview="${escapeHtml(preview)}" data-expanded="0"><strong>Ringkasan Jawaban:</strong> ${escapeHtml(preview)}</div>
              <div class="qa-actions-row">
                ${isLong ? `<button type="button" class="btn-link-sm toggle-qa-btn" data-target="qa-ans-${idx}">Baca Jawaban Lengkap ↓</button>` : `<span></span>`}
                ${item.url ? `<a href="${escapeHtml(item.url)}" target="_blank" rel="noopener" class="btn-link-sm">Sumber islamqa.info/id ↗</a>` : ""}
              </div>
            </article>`;
        })
        .join("")
    : `<div class="empty-state">Tidak ditemukan tanya-jawab serupa.</div>`;

  $("qaResultsList").querySelectorAll(".toggle-qa-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const box = $(btn.dataset.target);
      if (!box) return;
      const expanded = box.dataset.expanded === "1";
      box.innerHTML = `<strong>${expanded ? "Ringkasan Jawaban" : "Jawaban Lengkap"}:</strong> ${escapeHtml(expanded ? box.dataset.preview : box.dataset.full)}`;
      box.dataset.expanded = expanded ? "0" : "1";
      btn.textContent = expanded ? "Baca Jawaban Lengkap ↓" : "Tutup ↑";
    });
  });
}

function formatRagMarkdown(rawText) {
  let safe = escapeHtml(rawText);
  // Tidy extraneous whitespace between citation brackets and trailing punctuation
  safe = safe.replace(/\]\s+([.,;:!?])/g, "]$1");
  // Bold **text**
  safe = safe.replace(/\*\*([^*]{1,180})\*\*/g, "<strong>$1</strong>");
  // Linkify citations cleanly
  safe = safe.replace(/\[([^\]]{3,100})\]/g, (full, inside) => {
    const idRe = /(QA-\d+|QS\.?\s*\d+:\d+|[A-Za-z]+:\d+)/gi;
    if (!idRe.test(inside)) return full;
    idRe.lastIndex = 0;
    return inside.replace(idRe, (idMatch) => {
      const nid = normId(idMatch);
      return `<button type="button" class="cite-link" data-norm="${escapeHtml(nid)}">[${idMatch}]</button>`;
    });
  });

  // Render paragraphs and bullet lists cleanly
  const blocks = safe.trim().split(/\n{2,}/);
  return blocks
    .map((blk) => {
      const lines = blk.split("\n").map((l) => l.trimEnd());
      const allBullets = lines.every((l) => /^[-*•]\s+/.test(l.trim()) || /^\d+[.)]\s+/.test(l.trim()));
      if (allBullets && lines.length > 0) {
        const lis = lines
          .map((l) => `<li>${l.trim().replace(/^([-*•]|\d+[.)])\s+/, "")}</li>`)
          .join("");
        return `<ul class="rag-list">${lis}</ul>`;
      }
      return `<p>${lines.join("<br />")}</p>`;
    })
    .join("");
}

async function streamRagSummary(query, cacheKey, llmLabel) {
  $("ragStatusPill").textContent = `Menyusun via ${llmLabel || "LLM"}...`;
  $("ragSubtitle").textContent = `Model Generator: ${llmLabel || "LLM Terpilih"} • Berbasis Top-3 sumber per korpus`;
  $("ragBody").textContent = "";

  let rawBuffer = "";
  try {
    const res = await fetch("/api/rag/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, lang: "id", cache_key: cacheKey }),
      signal: state.activeRagController.signal,
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let sseBuf = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      sseBuf += decoder.decode(value, { stream: true });
      const lines = sseBuf.split("\n\n");
      sseBuf = lines.pop() || "";

      for (const block of lines) {
        const line = block.trim();
        if (!line.startsWith("data:")) continue;
        const payload = JSON.parse(line.slice(5).trim());
        if (payload.type === "token") {
          rawBuffer += payload.text || "";
          $("ragBody").textContent = rawBuffer + " ▌";
        } else if (payload.type === "done") {
          const finalTxt = payload.answer || rawBuffer;
          $("ragBody").innerHTML = formatRagMarkdown(finalTxt);
          $("ragBody").querySelectorAll(".cite-link").forEach((btn) => {
            btn.addEventListener("click", () => jumpToSourceCard(btn.dataset.norm));
          });
          $("ragStatusPill").textContent = `Selesai • ${payload.elapsed_s} dtk`;
          const valid = payload.valid_citations || [];
          const invalid = payload.invalid_citations || [];
          $("ragFooter").hidden = false;
          $("ragCitationBadges").innerHTML = [
            ...valid.map((v) => `<span class="cit-ok">${ICO_CHECK}${escapeHtml(v)}</span>`),
            ...invalid.map((inv) => `<span class="cit-warn">Di luar konteks: ${escapeHtml(inv)}</span>`),
          ].join("");
        } else if (payload.type === "error") {
          $("ragStatusPill").textContent = "Error LLM";
          $("ragBody").innerHTML = `<span style="color:#b91c1c">${escapeHtml(payload.message)}</span>`;
        }
      }
    }
  } catch (err) {
    if (err.name === "AbortError") return;
    $("ragStatusPill").textContent = "Gagal Stream";
    $("ragBody").textContent = `Gagal menghasilkan ringkasan AI: ${err.message}`;
  }
}

function jumpToSourceCard(normKey) {
  const target = state.sourceDomMap[normKey];
  if (!target) return;
  const isQa = target.tab === "qa";
  $("tabBtnDalil").classList.toggle("active", !isQa);
  $("tabBtnQa").classList.toggle("active", isQa);
  $("panelDalil").hidden = isQa;
  $("panelQa").hidden = !isQa;

  const el = $(target.domId);
  if (el) {
    el.scrollIntoView({ behavior: "smooth", block: "center" });
    el.classList.add("flash-highlight");
    setTimeout(() => el.classList.remove("flash-highlight"), 2000);
  }
}

/* ------------------------------------------------ Corpus Browsers */
async function loadQuranBrowse() {
  const surah = Number($("quranSurahSelect").value || 0);
  const q = $("quranFilterInput").value.trim();
  const container = $("quranBrowserContent");
  container.innerHTML = `<div class="empty-state">Memuat Al-Qur'an...</div>`;

  const url = `/api/browse/quran?surah=${surah}&q=${encodeURIComponent(q)}&page=${state.quranPage}&limit=20`;
  const res = await fetch(url);
  const data = await res.json();

  // Populate surah dropdown once
  if ($("quranSurahSelect").options.length <= 1 && Array.isArray(data.surahs)) {
    data.surahs.forEach((s) => {
      const opt = document.createElement("option");
      opt.value = String(s.surah);
      opt.textContent = `${s.surah}. ${s.surah_name} (${s.verse_count} ayat)`;
      $("quranSurahSelect").appendChild(opt);
    });
  }

  $("quranResetBtn").hidden = surah === 0 && !q;

  if (data.mode === "surahs") {
    $("quranPagination").innerHTML = "";
    container.innerHTML = `
      <div class="surahs-grid">
        ${data.surahs
          .map(
            (s) => `
            <button type="button" class="surah-tile" data-surah="${s.surah}">
              <div style="display:flex;align-items:center;">
                <span class="surah-num">${s.surah}</span>
                <div>
                  <strong style="display:block;font-size:0.92rem;">${escapeHtml(s.surah_name)}</strong>
                  <small style="color:#64748b;font-size:0.76rem;">${escapeHtml(s.revelation_type)} • ${s.verse_count} Ayat</small>
                </div>
              </div>
              <span style="color:#0f766e;font-weight:700;">→</span>
            </button>`
          )
          .join("")}
      </div>`;
    container.querySelectorAll(".surah-tile").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("quranSurahSelect").value = btn.dataset.surah;
        state.quranPage = 1;
        loadQuranBrowse();
      });
    });
    return;
  }

  const items = data.items || [];
  container.innerHTML = items.length
    ? `<div class="cards-stack">${items
        .map(
          (v) => `
          <article class="source-card">
            <div class="card-meta-row">
              <div class="tag-group">
                <span class="src-id-pill">${escapeHtml(v.source_id)}</span>
                <span class="tag-pill">${escapeHtml(v.surah_name)} • ${escapeHtml(v.revelation_type)} • Juz ${v.juz}</span>
              </div>
              <button type="button" class="btn-link-sm search-ref-btn" data-q="Penjelasan ${escapeHtml(v.source_id)} ${escapeHtml(v.surah_name)}">Cari Dalil &amp; Fatwa Terkait →</button>
            </div>
            <p class="card-arabic" dir="rtl">${escapeHtml(v.text_ar)}</p>
            <p class="card-body-id">${escapeHtml(v.text_id)}</p>
          </article>`
        )
        .join("")}</div>`
    : `<div class="empty-state">Ayat tidak ditemukan untuk kata kunci ini.</div>`;

  container.querySelectorAll(".search-ref-btn").forEach((b) => {
    b.addEventListener("click", () => runSearch(b.dataset.q));
  });
  renderPagination("quranPagination", data.page, data.pages, (p) => {
    state.quranPage = p;
    loadQuranBrowse();
  });
}

async function loadHadithBrowse() {
  const q = $("hadithFilterInput").value.trim();
  const container = $("hadithBrowserContent");
  container.innerHTML = `<div class="empty-state">Memuat hadis...</div>`;

  const url = `/api/browse/hadith?book=${encodeURIComponent(state.hadithBook)}&grade=${encodeURIComponent(state.hadithGrade)}&q=${encodeURIComponent(q)}&page=${state.hadithPage}&limit=12`;
  const res = await fetch(url);
  const data = await res.json();
  const items = data.items || [];

  container.innerHTML = items.length
    ? `<div class="browse-summary-bar">Menampilkan <strong>${items.length}</strong> dari <strong>${fmtNum(data.total)}</strong> hadis terverifikasi</div>` +
      items
        .map(
          (h) => `
          <article class="source-card">
            <div class="card-meta-row">
              <div class="tag-group">
                <span class="src-id-pill">${escapeHtml(h.source_id)}</span>
                <span class="tag-pill">${escapeHtml(h.book_name)} No. ${h.number}</span>
                ${h.grade ? `<span class="tag-pill ${h.grade.includes("Sahih") ? "tag-sahih" : ""}">${escapeHtml(h.grade)}</span>` : ""}
              </div>
            </div>
            ${h.text_ar ? `<p class="card-arabic" dir="rtl">${escapeHtml(h.text_ar.slice(0, 320))}${h.text_ar.length > 320 ? "..." : ""}</p>` : ""}
            <p class="card-body-id">${escapeHtml(h.text_id)}</p>
          </article>`
        )
        .join("")
    : `<div class="empty-state">Hadis tidak ditemukan.</div>`;

  renderPagination("hadithPagination", data.page, data.pages, (p) => {
    state.hadithPage = p;
    loadHadithBrowse();
  });
}

function renderQaCategoryPills() {
  const wrap = $("qaCategoryPills");
  if (!wrap || !state.meta) return;
  const cats = state.meta.categories || [];
  const total = (state.meta.corpus_stats || {}).islamqa || 5968;
  wrap.innerHTML = [
    `<button type="button" class="filter-pill ${state.qaKategori === "all" ? "active" : ""}" data-cat="all">Semua (${fmtNum(total)})</button>`,
    ...cats.map(
      (c) =>
        `<button type="button" class="filter-pill ${state.qaKategori === c.name ? "active" : ""}" data-cat="${escapeHtml(c.name)}">${escapeHtml(c.name)} (${fmtNum(c.count)})</button>`
    ),
  ].join("");
  wrap.querySelectorAll(".filter-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.qaKategori = btn.dataset.cat;
      state.qaPage = 1;
      renderQaCategoryPills();
      loadQaBrowse();
    });
  });
}

async function loadQaBrowse() {
  const q = $("qaFilterInput").value.trim();
  const container = $("qaBrowserContent");
  container.innerHTML = `<div class="empty-state">Memuat tanya-jawab IslamQA ID...</div>`;

  const url = `/api/browse/qa?kategori=${encodeURIComponent(state.qaKategori)}&q=${encodeURIComponent(q)}&page=${state.qaPage}&limit=10`;
  const res = await fetch(url);
  const data = await res.json();
  const items = data.items || [];

  container.innerHTML = items.length
    ? items
        .map(
          (item, idx) => `
          <article class="source-card">
            <div class="card-meta-row">
              <div class="tag-group">
                <span class="src-id-pill">${escapeHtml(item.source_id)}</span>
                <span class="tag-pill">${escapeHtml(item.kategori)}${item.subkategori ? " › " + escapeHtml(item.subkategori) : ""}</span>
              </div>
              <button type="button" class="btn-link-sm ask-from-qa" data-q="${escapeHtml(item.judul)}">Tanyakan ke RAG →</button>
            </div>
            <h3 class="qa-card-title">${escapeHtml(item.judul)}</h3>
            <div class="qa-card-q"><strong>Pertanyaan:</strong> ${escapeHtml(item.pertanyaan)}</div>
            <div class="qa-answer-box" id="bqa-${idx}">${escapeHtml(item.jawaban.slice(0, 480))}${item.jawaban.length > 480 ? "..." : ""}</div>
            <div class="qa-actions-row">
              ${item.url ? `<a href="${escapeHtml(item.url)}" target="_blank" rel="noopener" class="btn-link-sm">Buka islamqa.info/id ↗</a>` : `<span></span>`}
            </div>
          </article>`
        )
        .join("")
    : `<div class="empty-state">Artikel tidak ditemukan.</div>`;

  container.querySelectorAll(".ask-from-qa").forEach((btn) => {
    btn.addEventListener("click", () => runSearch(btn.dataset.q));
  });
  renderPagination("qaPagination", data.page, data.pages, (p) => {
    state.qaPage = p;
    loadQaBrowse();
  });
}

function renderPagination(elId, page, pages, onChange) {
  const el = $(elId);
  if (!el) return;
  if (pages <= 1) {
    el.innerHTML = "";
    return;
  }
  el.innerHTML = `
    <button type="button" class="btn-outline-sm" ${page <= 1 ? "disabled" : ""} id="${elId}-prev">← Sebelumnya</button>
    <span style="font-size:0.84rem;font-weight:600;">Halaman ${page} dari ${pages}</span>
    <button type="button" class="btn-outline-sm" ${page >= pages ? "disabled" : ""} id="${elId}-next">Berikutnya →</button>
  `;
  const prev = $(`${elId}-prev`);
  const next = $(`${elId}-next`);
  if (prev && page > 1) prev.addEventListener("click", () => onChange(page - 1));
  if (next && page < pages) next.addEventListener("click", () => onChange(page + 1));
}

/* ------------------------------------------------ Research Benchmark Drawer */
function openDrawer(tabKey = "ir") {
  $("drawerBackdrop").hidden = false;
  $("researchDrawer").hidden = false;
  switchDrawerTab(tabKey);
}

function closeDrawer() {
  $("drawerBackdrop").hidden = true;
  $("researchDrawer").hidden = true;
}

function switchDrawerTab(tabKey) {
  document.querySelectorAll(".d-tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.dtab === tabKey);
  });
  const body = $("drawerBody");
  const meta = state.meta || {};

  if (tabKey === "ir") {
    const ir = meta.retrieval_benchmarks || [];
    const ab = meta.improving_ablation || [];
    body.innerHTML = `
      <div class="winner-callout">
        <strong>${ICO_AWARD}Pemenang Tunggal (12 Metode): ${escapeHtml(meta.best_retriever_label || "Nomic-Embed-v2-MoE")}</strong>
        <p style="margin:6px 0 0;font-size:0.85rem;">${escapeHtml(meta.best_retriever_reason || "")}</p>
      </div>
      <h3 style="margin:0 0 10px;font-size:0.96rem;">Perbandingan 12 Metode Retrieval pada 3 Dataset Bahasa Indonesia</h3>
      <div class="bench-table-wrap">
        <table class="bench-table">
          <thead>
            <tr>
              <th>Metode</th>
              <th>P@5</th>
              <th>R@5</th>
              <th>F1@5</th>
              <th>Asli MRR</th>
              <th>Para MRR</th>
              <th>Qur'an MRR</th>
              <th>Hadis MRR</th>
              <th>Macro Comp.</th>
              <th>Latensi</th>
            </tr>
          </thead>
          <tbody>
            ${ir
              .map(
                (r) => `
              <tr class="${r.is_best ? "row-best" : ""}">
                <td>${escapeHtml(r.label)} ${r.is_best ? BADGE_BEST : ""}</td>
                <td>${r.macro_p5 != null ? r.macro_p5.toFixed(4) : "-"}</td>
                <td>${r.macro_r5 != null ? r.macro_r5.toFixed(4) : "-"}</td>
                <td>${r.macro_f1_5 != null ? r.macro_f1_5.toFixed(4) : "-"}</td>
                <td>${r.islamqa_asli_mrr10.toFixed(4)}</td>
                <td>${r.islamqa_para_mrr10.toFixed(4)}</td>
                <td>${r.quran_mrr10.toFixed(4)}</td>
                <td>${r.hadith_mrr10.toFixed(4)}</td>
                <td><strong>${r.macro_composite.toFixed(4)}</strong></td>
                <td>${r.avg_latency_ms} ms</td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table>
      </div>
      <h3 style="margin:16px 0 10px;font-size:0.96rem;">Analisis Improving: Progres RRF Setara → Weighted 3-Way → Multi-View Ensemble</h3>
      <div class="bench-table-wrap">
        <table class="bench-table">
          <thead>
            <tr>
              <th>Konfigurasi Improving</th>
              <th>P@5</th>
              <th>R@5</th>
              <th>F1@5</th>
              <th>Macro MRR@10</th>
              <th>Macro nDCG@10</th>
              <th>Macro R@10</th>
              <th>Macro Comp.</th>
            </tr>
          </thead>
          <tbody>
            ${ab
              .map(
                (a) => `
              <tr class="${a.config.startsWith("MV1") ? "row-best" : ""}">
                <td>${escapeHtml(a.config)} ${a.config.startsWith("MV1") ? BADGE_BEST : ""}</td>
                <td>${a.macro_p5 != null ? a.macro_p5.toFixed(4) : "-"}</td>
                <td>${a.macro_r5 != null ? a.macro_r5.toFixed(4) : "-"}</td>
                <td>${a.macro_f1_5 != null ? a.macro_f1_5.toFixed(4) : "-"}</td>
                <td>${a.macro_mrr10.toFixed(4)}</td>
                <td>${a.macro_ndcg10.toFixed(4)}</td>
                <td>${a.macro_recall10.toFixed(4)}</td>
                <td><strong>${a.macro_composite.toFixed(4)}</strong></td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table>
      </div>
    `;
  } else if (tabKey === "llm") {
    const llms = meta.llm_benchmarks || [];
    body.innerHTML = `
      <div class="winner-callout">
        <strong>${ICO_CPU}Pemenang LLM Generator (5 Model): ${escapeHtml(meta.best_llm_label || meta.best_llm)} (${escapeHtml(meta.best_llm_lab || "")})</strong>
        <p style="margin:6px 0 0;font-size:0.85rem;">${escapeHtml(meta.best_llm_reason || "")}</p>
      </div>
      <div class="bench-table-wrap">
        <table class="bench-table">
          <thead>
            <tr>
              <th>#</th>
              <th>Model LLM</th>
              <th>Lab</th>
              <th>Composite</th>
              <th>Presisi Sitasi</th>
              <th>Halusinasi</th>
              <th>Faithfulness</th>
              <th>Answer Sim</th>
              <th>ROUGE-L</th>
              <th>Latensi</th>
            </tr>
          </thead>
          <tbody>
            ${llms
              .map(
                (l) => `
              <tr class="${l.is_best ? "row-best" : ""}">
                <td>${l.rank}</td>
                <td>${escapeHtml(l.display_name)} ${l.is_best ? BADGE_BEST : ""}</td>
                <td>${escapeHtml(l.lab)}</td>
                <td><strong>${l.composite_score.toFixed(4)}</strong></td>
                <td>${(l.citation_precision * 100).toFixed(1)}%</td>
                <td>${l.hallucinated_citations.toFixed(2)}</td>
                <td>${l.context_faithfulness.toFixed(4)}</td>
                <td>${l.answer_similarity.toFixed(4)}</td>
                <td>${l.rouge_l_f1.toFixed(4)}</td>
                <td>${l.latency_s} s</td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table>
      </div>
    `;
  } else {
    const cs = meta.corpus_stats || {};
    body.innerHTML = `
      <div class="winner-callout">
        <strong>Arsitektur End-to-End AL-MIZAN v2 (100% Bahasa Indonesia)</strong>
        <p style="margin:6px 0 0;font-size:0.85rem;">
          Alur riset dimulai dari pengumpulan data (scraping resmi sitemap islamqa.info/id &amp; API Al-Qur'an/Hadis),
          filtering ketat, preprocessing Sastrawi ID, evaluasi 12 metode IR pada 3 dataset, perbaikan (Improving Multi-View),
          hingga evaluasi 5 model LLM Ollama.
        </p>
      </div>
      <div class="bench-table-wrap">
        <table class="bench-table">
          <thead><tr><th>Sumber Korpus</th><th>Total Bersih</th><th>Keterangan Filtering &amp; Karakteristik</th></tr></thead>
          <tbody>
            <tr><td><strong>IslamQA ID</strong> (https://islamqa.info/id)</td><td>${fmtNum(cs.islamqa)} dokumen</td><td>5.970 URL sitemap → 2 kosong/pendek difilter → 5.968 tanya-jawab di 11 kategori</td></tr>
            <tr><td><strong>Al-Qur'an ID</strong> (Kemenag RI)</td><td>${fmtNum(cs.quran)} ayat</td><td>114 Surah, 30 Juz (4.613 Makkiyah, 1.623 Madaniyah), 100% terjemahan ID + Arab</td></tr>
            <tr><td><strong>Hadis ID</strong> (5 Kitab Utama)</td><td>${fmtNum(cs.hadith)} hadis</td><td>26.725 mentah → 2.404 tanpa terjemahan ID difilter → 24.321 bersih (Bukhari, Nasa'i, Abu Dawud, Ibnu Majah, Tirmidzi)</td></tr>
          </tbody>
        </table>
      </div>
      <p style="font-size:0.86rem;color:#334155;line-height:1.65;">
        <strong>Insight Karakteristik Tiap Dataset:</strong> Pada <em>IslamQA Parafrase</em>, kosakata sehari-hari berbeda dari istilah kitab, sehingga bi-encoder besar seperti <code>BGE-M3</code> (MRR 0.5905) dan <code>Nomic-Embed-v2-MoE</code> (0.5006) jauh mengungguli BM25 (0.2329). Pada <em>Al-Qur'an ID</em> yang ayatnya ringkas &amp; metaforis, <code>Nomic-v2</code> mencapai MRR tertinggi (0.2007). Sebaliknya, pada <em>Hadis ID</em> yang memuat nama sahabat dan istilah fikih eksplisit, sinyal leksikal BM25 sangat membantu saat digabung ke Multi-View Ensemble <code>MV1</code> (Hadis MRR naik menjadi 0.0817, Macro Composite 0.3817).
      </p>
    `;
  }
}

/* ------------------------------------------------ Modal 60 Soal Uji */
function renderTestQuestionsModal() {
  const list = $("testQList");
  const allQ = (state.meta && state.meta.test_questions) || [];
  const filtered = state.testQKind === "all" ? allQ : allQ.filter((q) => q.jenis === state.testQKind);

  list.innerHTML = filtered
    .map(
      (q) => `
      <button type="button" class="tq-item" data-q="${escapeHtml(q.query)}">
        <div style="display:flex;justify-content:space-between;gap:8px;margin-bottom:4px;">
          <span class="src-id-pill">${escapeHtml(q.query_id)} • ${escapeHtml(q.jenis.toUpperCase())}</span>
          <span class="tag-pill">${escapeHtml(q.kategori)} (GT: QA-${escapeHtml(q.doc_id)})</span>
        </div>
        <div style="font-size:0.88rem;font-weight:600;color:#0f172a;">${escapeHtml(q.query)}</div>
      </button>`
    )
    .join("");

  list.querySelectorAll(".tq-item").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("testQBackdrop").hidden = true;
      runSearch(btn.dataset.q);
    });
  });
}

/* ------------------------------------------------ Event Bindings */
function bindEvents() {
  $("brandHomeLink").addEventListener("click", (e) => {
    e.preventDefault();
    switchView("home");
  });

  document.querySelectorAll("[data-nav]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.nav));
  });

  document.querySelectorAll("[data-drawer]").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("mobileNav").hidden = true;
      openDrawer(btn.dataset.drawer);
    });
  });

  document.querySelectorAll("[data-action]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const act = btn.dataset.action;
      if (act === "ask") {
        $("searchInput").focus();
        $("searchInput").scrollIntoView({ behavior: "smooth", block: "center" });
      } else if (act === "fiqih") {
        state.qaKategori = "Fiqih dan Usul Fiqih";
        state.qaPage = 1;
        switchView("qa");
        renderQaCategoryPills();
        loadQaBrowse();
      }
    });
  });

  $("navFocusSearchBtn").addEventListener("click", () => {
    $("searchInput").focus();
    window.scrollTo({ top: 0, behavior: "smooth" });
  });

  $("navAskAiBtn").addEventListener("click", () => {
    const q = $("searchInput").value.trim() || "Bagaimana hukum bunga bank dan riba dalam Islam?";
    runSearch(q);
  });

  $("cardAskAiBtn").addEventListener("click", () => {
    const q = $("searchInput").value.trim() || "Bagaimana hukum bunga bank dan riba dalam Islam?";
    runSearch(q);
  });

  $("mobileMenuBtn").addEventListener("click", () => {
    $("mobileNav").hidden = !$("mobileNav").hidden;
  });

  $("heroSearchForm").addEventListener("submit", (e) => {
    e.preventDefault();
    runSearch($("searchInput").value);
  });

  $("rotateDailyBtn").addEventListener("click", () => {
    state.dailySeed += 1;
    loadDaily(state.dailySeed);
  });
  $("rotateHadithBtn").addEventListener("click", () => {
    state.dailySeed += 1;
    loadDaily(state.dailySeed);
  });

  $("searchFromDailyAyahBtn").addEventListener("click", () => runSearch(state.dailyAyahQuery));
  $("backHomeFromSearch").addEventListener("click", () => switchView("home"));

  document.querySelectorAll(".res-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const isQa = btn.dataset.resTab === "qa";
      $("tabBtnDalil").classList.toggle("active", !isQa);
      $("tabBtnQa").classList.toggle("active", isQa);
      $("panelDalil").hidden = isQa;
      $("panelQa").hidden = !isQa;
    });
  });

  // Browsers toolbar events
  $("quranFilterBtn").addEventListener("click", () => {
    state.quranPage = 1;
    loadQuranBrowse();
  });
  $("quranFilterInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      state.quranPage = 1;
      loadQuranBrowse();
    }
  });
  $("quranSurahSelect").addEventListener("change", () => {
    state.quranPage = 1;
    loadQuranBrowse();
  });
  $("quranResetBtn").addEventListener("click", () => {
    $("quranSurahSelect").value = "0";
    $("quranFilterInput").value = "";
    state.quranPage = 1;
    loadQuranBrowse();
  });

  $("hadithBookPills").querySelectorAll(".filter-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("hadithBookPills").querySelectorAll(".filter-pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.hadithBook = btn.dataset.book;
      state.hadithPage = 1;
      loadHadithBrowse();
    });
  });
  $("hadithGradeSelect").addEventListener("change", (e) => {
    state.hadithGrade = e.target.value;
    state.hadithPage = 1;
    loadHadithBrowse();
  });
  $("hadithFilterBtn").addEventListener("click", () => {
    state.hadithPage = 1;
    loadHadithBrowse();
  });
  $("hadithFilterInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      state.hadithPage = 1;
      loadHadithBrowse();
    }
  });

  $("qaFilterBtn").addEventListener("click", () => {
    state.qaPage = 1;
    loadQaBrowse();
  });
  $("qaFilterInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      state.qaPage = 1;
      loadQaBrowse();
    }
  });

  // Drawer & modal events
  $("closeDrawerBtn").addEventListener("click", closeDrawer);
  $("drawerBackdrop").addEventListener("click", closeDrawer);
  document.querySelectorAll(".d-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchDrawerTab(btn.dataset.dtab));
  });

  $("openTestQuestionsBtn").addEventListener("click", () => {
    $("testQBackdrop").hidden = false;
  });
  $("closeTestQBtn").addEventListener("click", () => {
    $("testQBackdrop").hidden = true;
  });
  $("testQBackdrop").querySelectorAll("[data-qkind]").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("testQBackdrop").querySelectorAll("[data-qkind]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.testQKind = btn.dataset.qkind;
      renderTestQuestionsModal();
    });
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeDrawer();
      $("testQBackdrop").hidden = true;
    }
  });
}

document.addEventListener("DOMContentLoaded", initApp);
