/* AL-MIZAN — Interactive Frontend Logic */

(function () {
  "use strict";

  const FALLBACK_SUGGESTIONS = [
    { query: "Bagaimana hukum bunga bank dan riba?", lang: "id", category: "Muamalah" },
    { query: "Bolehkah ghibah sesuai fakta?", lang: "id", category: "Akhlak" },
    { query: "Cara berbakti kepada orang tua dalam Islam", lang: "id", category: "Keluarga" },
    { query: "What does envy mean in Islam?", lang: "en", category: "Heart & Soul" },
    { query: "What rewards does Islam promise for patience during hardship?", lang: "en", category: "Character" },
  ];

  const state = {
    meta: null,
    activeTab: "dalil",
    dalilFilter: "all",
    currentSearch: null,
    sourceIndex: new Map(),
    searchController: null,
    streamController: null,
    highlightTimer: null,
    isSearching: false,
    searchGen: 0,
    qaTranslators: [],
  };

  // DOM References
  const el = {
    ambientLight: document.getElementById("ambientLight"),
    headerModelText: document.getElementById("headerModelText"),
    openDrawerBtn: document.getElementById("openDrawerBtn"),
    closeDrawerBtn: document.getElementById("closeDrawerBtn"),
    drawerBackdrop: document.getElementById("drawerBackdrop"),
    benchmarkDrawer: document.getElementById("benchmarkDrawer"),
    drawerBody: document.getElementById("drawerBody"),

    searchForm: document.getElementById("searchForm"),
    queryInput: document.getElementById("queryInput"),
    clearBtn: document.getElementById("clearBtn"),
    searchBtn: document.getElementById("searchBtn"),
    suggestionsList: document.getElementById("suggestionsList"),
    searchStatusLine: document.getElementById("searchStatusLine"),

    welcomeSection: document.getElementById("welcomeSection"),
    resultsSection: document.getElementById("resultsSection"),
    searchErrorBanner: document.getElementById("searchErrorBanner"),

    ragCard: document.getElementById("ragCard"),
    ragStatusText: document.getElementById("ragStatusText"),
    ragSpinner: document.getElementById("ragSpinner"),
    ragModelBadge: document.getElementById("ragModelBadge"),
    ragBody: document.getElementById("ragBody"),
    ragFooter: document.getElementById("ragFooter"),
    ragCitationBadge: document.getElementById("ragCitationBadge"),
    ragTimingBadge: document.getElementById("ragTimingBadge"),

    tabBtns: Array.from(document.querySelectorAll(".tab-btn")),
    tabIndicator: document.getElementById("tabIndicator"),
    countDalil: document.getElementById("countDalil"),
    countQuestions: document.getElementById("countQuestions"),
    panelDalil: document.getElementById("panelDalil"),
    panelQuestions: document.getElementById("panelQuestions"),

    filterChips: Array.from(document.querySelectorAll(".filter-chip")),
    chipAllCount: document.getElementById("chipAllCount"),
    chipQuranCount: document.getElementById("chipQuranCount"),
    chipHadithCount: document.getElementById("chipHadithCount"),
    dalilResultsContainer: document.getElementById("dalilResultsContainer"),
    questionsAccordion: document.getElementById("questionsAccordion"),
  };

  // ------------------------------------------------------------------ Helpers
  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function cleanDisplayText(value) {
    return String(value ?? "").replace(/`/g, "‘");
  }

  function normalizeId(sourceId) {
    return String(sourceId ?? "")
      .replace(/[\s.']/g, "")
      .toLowerCase();
  }

  function formatNumber(n) {
    return Number(n || 0).toLocaleString("id-ID");
  }

  function relevanceClass(label) {
    if (label === "Sangat Relevan") return "rel-high";
    if (label === "Relevan") return "rel-mid";
    return "rel-low";
  }

  async function copyTextToClipboard(text, btn) {
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
      } else {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.style.position = "fixed";
        ta.style.left = "-9999px";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
      }
      if (btn) {
        const prev = btn.textContent;
        btn.classList.add("is-copied");
        btn.textContent = "Tersalin ✓";
        setTimeout(() => {
          btn.classList.remove("is-copied");
          btn.textContent = prev;
        }, 1600);
      }
    } catch (_) {
      // Ignore clipboard failure silently
    }
  }

  // ------------------------------------------------------------------ Ambient Light
  function initAmbientLight() {
    if (!el.ambientLight) return;
    let rafId = null;
    let latestX = window.innerWidth * 0.5;
    let latestY = window.innerHeight * 0.2;

    document.addEventListener(
      "pointermove",
      (ev) => {
        latestX = ev.clientX;
        latestY = ev.clientY;
        if (rafId !== null) return;
        rafId = requestAnimationFrame(() => {
          el.ambientLight.style.setProperty("--mouse-x", `${latestX}px`);
          el.ambientLight.style.setProperty("--mouse-y", `${latestY}px`);
          rafId = null;
        });
      },
      { passive: true }
    );
  }

  // ------------------------------------------------------------------ Meta & Suggestions
  async function fetchMeta() {
    try {
      const resp = await fetch("/api/meta", { cache: "no-store" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      state.meta = data;
      updateHeaderMeta(data);
      renderSuggestions(data.suggestions || FALLBACK_SUGGESTIONS);
      if (el.benchmarkDrawer.classList.contains("is-open")) {
        renderDrawerContent(data);
      }
    } catch (_) {
      renderSuggestions(FALLBACK_SUGGESTIONS);
    }
  }

  function updateHeaderMeta(meta) {
    if (!meta || !el.headerModelText) return;
    const ret = (meta.best_retriever || "dense").toUpperCase();
    const llm = meta.best_llm || "llama3.2:3b";
    const total = formatNumber(meta.corpus_stats?.total || 48711);
    el.headerModelText.textContent = `${ret} · ${llm} · ${total} Rujukan`;
  }

  function renderSuggestions(suggestions) {
    if (!el.suggestionsList) return;
    el.suggestionsList.innerHTML = "";
    const items = Array.isArray(suggestions) && suggestions.length ? suggestions : FALLBACK_SUGGESTIONS;
    items.forEach((item) => {
      const q = typeof item === "string" ? item : item.query;
      const lang = typeof item === "string" ? "" : (item.lang || "").toUpperCase();
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "suggestion-pill";
      btn.setAttribute("role", "listitem");
      btn.innerHTML = `${lang ? `<span class="suggestion-lang">${escapeHtml(lang)}</span>` : ""}<span>${escapeHtml(q)}</span>`;
      btn.addEventListener("click", () => {
        el.queryInput.value = q;
        syncClearButton();
        runSearch(q);
      });
      el.suggestionsList.appendChild(btn);
    });
  }

  // ------------------------------------------------------------------ Tabs & Spring Indicator
  function positionTabIndicator() {
    const activeBtn = el.tabBtns.find((b) => b.dataset.tab === state.activeTab);
    if (!activeBtn || !el.tabIndicator) return;
    el.tabIndicator.style.width = `${activeBtn.offsetWidth}px`;
    el.tabIndicator.style.transform = `translateX(${activeBtn.offsetLeft}px)`;
  }

  function switchTab(tabName) {
    if (tabName !== "dalil" && tabName !== "questions") return;
    state.activeTab = tabName;

    el.tabBtns.forEach((btn) => {
      const isAct = btn.dataset.tab === tabName;
      btn.classList.toggle("is-active", isAct);
      btn.setAttribute("aria-selected", isAct ? "true" : "false");
    });

    el.panelDalil.classList.toggle("hidden", tabName !== "dalil");
    el.panelDalil.classList.toggle("is-active", tabName === "dalil");
    el.panelQuestions.classList.toggle("hidden", tabName !== "questions");
    el.panelQuestions.classList.toggle("is-active", tabName === "questions");

    requestAnimationFrame(positionTabIndicator);
  }

  function setDalilFilter(filter) {
    state.dalilFilter = filter;
    el.filterChips.forEach((chip) => {
      chip.classList.toggle("is-active", chip.dataset.filter === filter);
    });
    if (state.currentSearch) {
      renderDalilResults(state.currentSearch);
    }
  }

  // ------------------------------------------------------------------ Citation Rendering & Navigation
  const CITE_ID_REGEX = /(QA\s*-\s*\d+|QS\.?\s*\d+\s*:\s*\d+|[A-Za-z][A-Za-z' ]{1,20}:\s*\d+)/gi;
  const BRACKET_REGEX = /\[([^\]]{2,100})\]/g;

  function renderAnswerWithCitations(rawText) {
    const escaped = escapeHtml(cleanDisplayText(rawText));

    const withCitations = escaped.replace(BRACKET_REGEX, (fullMatch, inside) => {
      const matches = inside.match(CITE_ID_REGEX);
      if (!matches || matches.length === 0) {
        return fullMatch;
      }

      // Render each ID inside the bracket as a clickable brass pill
      const pills = matches.map((idText) => {
        const trimmed = idText.trim();
        const norm = normalizeId(trimmed);
        const found = state.sourceIndex.has(norm);
        const cls = found ? "cite-pill" : "cite-pill is-unmatched";
        const title = found
          ? `Lihat rujukan ${trimmed}`
          : "ID tidak tercantum pada hasil penelusuran saat ini";
        return `<button type="button" class="${cls}" data-cite-norm="${escapeHtml(norm)}" title="${escapeHtml(title)}">[${escapeHtml(trimmed)}]</button>`;
      });

      return pills.join(" ");
    });

    // Basic markdown bold support (**text**) without disrupting pills
    return withCitations.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
  }

  function jumpToCitation(normId) {
    const target = state.sourceIndex.get(normId);
    if (!target) return;

    if (target.tab === "dalil") {
      switchTab("dalil");
      if (state.dalilFilter !== "all" && state.dalilFilter !== target.kind) {
        setDalilFilter("all");
      }
    } else {
      switchTab("questions");
      const itemEl = document.getElementById(target.cardId);
      if (itemEl && !itemEl.classList.contains("is-open")) {
        itemEl.classList.add("is-open");
        const trig = itemEl.querySelector(".qa-trigger");
        if (trig) trig.setAttribute("aria-expanded", "true");
      }
    }

    setTimeout(() => {
      const card = document.getElementById(target.cardId);
      if (!card) return;
      card.scrollIntoView({ behavior: "smooth", block: "center" });

      if (state.highlightTimer) clearTimeout(state.highlightTimer);
      document.querySelectorAll(".is-highlighted").forEach((n) => n.classList.remove("is-highlighted"));
      void card.offsetWidth; // trigger animation restart
      card.classList.add("is-highlighted");
      state.highlightTimer = setTimeout(() => {
        card.classList.remove("is-highlighted");
      }, 2400);
    }, 60);
  }

  // ------------------------------------------------------------------ Search & Streaming Flow
  function syncClearButton() {
    const hasVal = el.queryInput.value.trim().length > 0;
    el.clearBtn.classList.toggle("hidden", !hasVal);
  }

  function resetToHome() {
    if (state.searchController) state.searchController.abort();
    if (state.streamController) state.streamController.abort();
    state.currentSearch = null;
    state.sourceIndex.clear();
    el.queryInput.value = "";
    syncClearButton();
    el.searchStatusLine.classList.add("hidden");
    el.searchStatusLine.innerHTML = "";
    el.resultsSection.classList.add("hidden");
    el.welcomeSection.classList.remove("hidden");
    el.queryInput.focus();
  }

  async function runSearch(rawQuery) {
    const query = String(rawQuery || "").trim();
    if (!query) return;

    if (state.searchController) state.searchController.abort();
    if (state.streamController) state.streamController.abort();

    state.searchController = new AbortController();
    state.searchGen += 1;
    state.qaTranslators = [];
    state.isSearching = true;
    el.searchBtn.disabled = true;
    el.searchBtn.textContent = "Menelusuri...";

    el.welcomeSection.classList.add("hidden");
    el.resultsSection.classList.remove("hidden");
    el.searchErrorBanner.classList.add("hidden");
    el.searchErrorBanner.textContent = "";

    el.searchStatusLine.classList.remove("hidden");
    el.searchStatusLine.innerHTML = "Menelusuri 48.711 dokumen Al-Qur'an, Hadis, dan IslamQA...";

    // Prepare RAG loading state
    el.ragCard.classList.remove("hidden");
    el.ragSpinner.className = "rag-spinner";
    el.ragStatusText.textContent = "Menunggu hasil rujukan teratas...";
    el.ragModelBadge.textContent = state.meta?.best_llm || "LLM Aktif";
    el.ragFooter.classList.add("hidden");
    el.ragBody.classList.remove("is-error");
    el.ragBody.innerHTML = `
      <div class="rag-skeleton">
        <div class="skeleton-line w-92"></div>
        <div class="skeleton-line w-85"></div>
        <div class="skeleton-line w-68"></div>
      </div>
    `;

    el.dalilResultsContainer.innerHTML = `<div class="empty-state">Sedang mengambil ayat Al-Qur'an &amp; hadis yang relevan...</div>`;
    el.questionsAccordion.innerHTML = `<div class="empty-state">Sedang mengambil tanya-jawab serupa...</div>`;
    requestAnimationFrame(positionTabIndicator);

    try {
      const resp = await fetch("/api/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, k_quran: 5, k_hadith: 5, k_questions: 5 }),
        signal: state.searchController.signal,
      });

      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(data.detail || `Server mengembalikan status ${resp.status}`);
      }

      state.currentSearch = data;
      buildSourceIndex(data);
      renderSearchStatusLine(data);
      renderAllResults(data);

      // Start SSE streaming for AI RAG summary using cached retrieval
      startRagStream(data);
    } catch (err) {
      if (err.name === "AbortError") return;
      el.ragCard.classList.add("hidden");
      el.searchStatusLine.classList.add("hidden");
      el.searchErrorBanner.classList.remove("hidden");
      el.searchErrorBanner.textContent = err.message || "Terjadi kendala saat menelusuri korpus.";
      el.dalilResultsContainer.innerHTML = "";
      el.questionsAccordion.innerHTML = "";
    } finally {
      state.isSearching = false;
      el.searchBtn.disabled = false;
      el.searchBtn.textContent = "Telusuri";
    }
  }

  function buildSourceIndex(data) {
    state.sourceIndex.clear();
    (data.quran || []).forEach((item, idx) => {
      const cardId = `card-quran-${idx}`;
      state.sourceIndex.set(normalizeId(item.source_id), { tab: "dalil", kind: "quran", cardId });
      state.sourceIndex.set(normalizeId(item.doc_id), { tab: "dalil", kind: "quran", cardId });
    });
    (data.hadith || []).forEach((item, idx) => {
      const cardId = `card-hadith-${idx}`;
      state.sourceIndex.set(normalizeId(item.source_id), { tab: "dalil", kind: "hadith", cardId });
    });
    (data.questions || []).forEach((item, idx) => {
      const cardId = `card-qa-${idx}`;
      state.sourceIndex.set(normalizeId(item.source_id), { tab: "questions", kind: "question", cardId });
      state.sourceIndex.set(normalizeId(`QA-${item.doc_id}`), { tab: "questions", kind: "question", cardId });
    });
  }

  function renderSearchStatusLine(data) {
    const ms = Number(data.elapsed_ms || 0).toFixed(1);
    if (data.translated_query) {
      el.searchStatusLine.innerHTML = `
        <span>Menelusuri korpus dengan padanan:</span>
        <strong>“${escapeHtml(data.translated_query)}”</strong>
        <span>·</span>
        <span class="mono-metric">Waktu telusur: ${escapeHtml(ms)} ms</span>
      `;
    } else {
      el.searchStatusLine.innerHTML = `
        <span>Menelusuri korpus (Bahasa Inggris)</span>
        <span>·</span>
        <span class="mono-metric">Waktu telusur: ${escapeHtml(ms)} ms</span>
      `;
    }
    el.searchStatusLine.classList.remove("hidden");
  }

  function renderAllResults(data) {
    const qCount = (data.quran || []).length;
    const hCount = (data.hadith || []).length;
    const qaCount = (data.questions || []).length;

    el.countDalil.textContent = String(qCount + hCount);
    el.countQuestions.textContent = String(qaCount);
    el.chipAllCount.textContent = String(qCount + hCount);
    el.chipQuranCount.textContent = String(qCount);
    el.chipHadithCount.textContent = String(hCount);

    renderDalilResults(data);
    renderQuestionAccordion(data.questions || []);
    requestAnimationFrame(positionTabIndicator);
  }

  function renderDalilResults(data) {
    const quran = data.quran || [];
    const hadith = data.hadith || [];
    const filter = state.dalilFilter;

    el.dalilResultsContainer.innerHTML = "";
    const showQuran = filter === "all" || filter === "quran";
    const showHadith = filter === "all" || filter === "hadith";

    let renderedAny = false;

    if (showQuran && quran.length > 0) {
      renderedAny = true;
      const group = document.createElement("section");
      group.innerHTML = `<h3 class="dalil-section-title">Al-Qur'an <span class="sec-count">${quran.length} ayat</span></h3>`;
      const list = document.createElement("div");
      list.className = "dalil-list";

      quran.forEach((item, idx) => {
        const card = document.createElement("article");
        card.className = "dalil-card";
        card.id = `card-quran-${idx}`;
        const titleRef = `QS. ${item.surah_name} : ${item.ayah}`;
        const relCls = relevanceClass(item.relevance_label);
        const hasId = Boolean(item.text_id && item.text_id.trim());
        const initialLang = hasId ? "id" : "en";
        const initialText = hasId ? item.text_id : item.text_en;
        const langToggleBtn = hasId
          ? `<button type="button" class="btn-copy btn-lang-toggle" data-lang="${initialLang}">Lihat EN</button>`
          : "";

        card.innerHTML = `
          <div class="dalil-meta">
            <div class="dalil-left">
              <span class="source-id-pill">${escapeHtml(item.source_id)}</span>
              <span class="dalil-ref-name">${escapeHtml(titleRef)}</span>
            </div>
            <div class="dalil-right">
              <span class="rel-badge ${relCls}">${escapeHtml(item.relevance_label)}</span>
              <span class="score-mono">${escapeHtml(item.similarity_pct)}%</span>
              ${langToggleBtn}
              <button type="button" class="btn-copy btn-copy-main" data-copy-target="quran-${idx}">Salin</button>
            </div>
          </div>
          <div class="arabic-text" lang="ar" dir="rtl">${escapeHtml(item.text_ar)}</div>
          <p class="translation-text">“${escapeHtml(cleanDisplayText(initialText))}”</p>
        `;

        const transEl = card.querySelector(".translation-text");
        const toggleBtn = card.querySelector(".btn-lang-toggle");
        if (toggleBtn) {
          toggleBtn.addEventListener("click", () => {
            const nextLang = toggleBtn.dataset.lang === "id" ? "en" : "id";
            toggleBtn.dataset.lang = nextLang;
            toggleBtn.textContent = nextLang === "id" ? "Lihat EN" : "Lihat ID";
            const nextTxt = nextLang === "id" ? item.text_id : item.text_en;
            transEl.textContent = `“${cleanDisplayText(nextTxt)}”`;
          });
        }

        const copyBtn = card.querySelector(".btn-copy-main");
        copyBtn.addEventListener("click", () => {
          const activeTxt = toggleBtn && toggleBtn.dataset.lang === "en" ? item.text_en : initialText;
          const payload = `[${item.source_id}] ${titleRef}\n${item.text_ar}\n"${activeTxt}"`;
          copyTextToClipboard(payload, copyBtn);
        });
        list.appendChild(card);
      });

      group.appendChild(list);
      el.dalilResultsContainer.appendChild(group);
    }

    if (showHadith && hadith.length > 0) {
      renderedAny = true;
      const group = document.createElement("section");
      group.innerHTML = `<h3 class="dalil-section-title">Hadis Nabawi <span class="sec-count">${hadith.length} riwayat</span></h3>`;
      const list = document.createElement("div");
      list.className = "dalil-list";

      hadith.forEach((item, idx) => {
        const card = document.createElement("article");
        card.className = "dalil-card";
        card.id = `card-hadith-${idx}`;
        const titleRef = `${item.book_name} · No. ${item.number}`;
        const relCls = relevanceClass(item.relevance_label);
        const gradeHtml = item.grade
          ? `<span class="hadith-grade-pill" title="${escapeHtml(item.grade)}">${escapeHtml(item.grade)}</span>`
          : "";
        const hasId = Boolean(item.text_id && item.text_id.trim());
        const initialLang = hasId ? "id" : "en";
        const initialText = hasId ? item.text_id : item.text_en;
        const langToggleBtn = hasId
          ? `<button type="button" class="btn-copy btn-lang-toggle" data-lang="${initialLang}">Lihat EN</button>`
          : "";

        card.innerHTML = `
          <div class="dalil-meta">
            <div class="dalil-left">
              <span class="source-id-pill">${escapeHtml(item.source_id)}</span>
              <span class="dalil-ref-name">${escapeHtml(titleRef)}</span>
              ${gradeHtml}
            </div>
            <div class="dalil-right">
              <span class="rel-badge ${relCls}">${escapeHtml(item.relevance_label)}</span>
              <span class="score-mono">${escapeHtml(item.similarity_pct)}%</span>
              ${langToggleBtn}
              <button type="button" class="btn-copy btn-copy-main" data-copy-target="hadith-${idx}">Salin</button>
            </div>
          </div>
          ${item.text_ar ? `<div class="arabic-text" lang="ar" dir="rtl">${escapeHtml(item.text_ar)}</div>` : ""}
          <p class="translation-text">“${escapeHtml(cleanDisplayText(initialText))}”</p>
        `;

        const transEl = card.querySelector(".translation-text");
        const toggleBtn = card.querySelector(".btn-lang-toggle");
        if (toggleBtn) {
          toggleBtn.addEventListener("click", () => {
            const nextLang = toggleBtn.dataset.lang === "id" ? "en" : "id";
            toggleBtn.dataset.lang = nextLang;
            toggleBtn.textContent = nextLang === "id" ? "Lihat EN" : "Lihat ID";
            const nextTxt = nextLang === "id" ? item.text_id : item.text_en;
            transEl.textContent = `“${cleanDisplayText(nextTxt)}”`;
          });
        }

        const copyBtn = card.querySelector(".btn-copy-main");
        copyBtn.addEventListener("click", () => {
          const gradeLine = item.grade ? ` (${item.grade})` : "";
          const activeTxt = toggleBtn && toggleBtn.dataset.lang === "en" ? item.text_en : initialText;
          const payload = `[${item.source_id}] ${titleRef}${gradeLine}\n${item.text_ar ? item.text_ar + "\n" : ""}"${activeTxt}"`;
          copyTextToClipboard(payload, copyBtn);
        });
        list.appendChild(card);
      });

      group.appendChild(list);
      el.dalilResultsContainer.appendChild(group);
    }

    if (!renderedAny) {
      el.dalilResultsContainer.innerHTML = `<div class="empty-state">Tidak ada ayat atau hadis yang cocok untuk filter ini. Coba kata kunci yang lebih umum atau ubah filter ke “Semua”.</div>`;
    }
  }

  function renderQuestionAccordion(questions) {
    el.questionsAccordion.innerHTML = "";
    state.qaTranslators = [];
    if (!questions.length) {
      el.questionsAccordion.innerHTML = `<div class="empty-state">Belum ditemukan tanya-jawab serupa pada korpus IslamQA untuk pertanyaan ini.</div>`;
      return;
    }

    questions.forEach((item, idx) => {
      const numStr = String(idx + 1).padStart(2, "0");
      const isOpen = idx === 0;
      const article = document.createElement("article");
      article.className = `qa-item${isOpen ? " is-open" : ""}`;
      article.id = `card-qa-${idx}`;

      const relCls = relevanceClass(item.relevance_label);
      const catText = item.subkategori ? `${item.kategori} › ${item.subkategori}` : item.kategori;

      const fullAns = cleanDisplayText(item.jawaban || "");
      const isLongAns = fullAns.length > 920;
      const shortAns = isLongAns ? fullAns.slice(0, 760).replace(/\s+\S*$/, "") + " ..." : fullAns;

      article.innerHTML = `
        <button type="button" class="qa-trigger" aria-expanded="${isOpen ? "true" : "false"}">
          <span class="qa-num">${numStr}</span>
          <span class="qa-head-main">
            <span class="qa-title">${escapeHtml(cleanDisplayText(item.judul))}</span>
            <span class="qa-submeta">
              <span class="source-id-pill">${escapeHtml(item.source_id)}</span>
              ${catText ? `<span class="qa-cat-text">${escapeHtml(catText)}</span>` : ""}
            </span>
          </span>
          <span class="qa-head-right">
            <span class="rel-badge ${relCls}">${escapeHtml(item.relevance_label)}</span>
            <span class="score-mono">${escapeHtml(item.similarity_pct)}%</span>
            <svg class="qa-chevron" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <path d="M6 9L12 15L18 9" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" />
            </svg>
          </span>
        </button>

        <div class="qa-content">
          <div class="qa-block">
            <span class="qa-block-label">Pertanyaan</span>
            <p class="qa-question-text">${escapeHtml(cleanDisplayText(item.pertanyaan))}</p>
          </div>
          <div class="qa-block">
            <span class="qa-block-label">Jawaban Rujukan</span>
            <p class="qa-answer-text" data-expanded="false">${escapeHtml(shortAns)}</p>
            ${isLongAns ? `<button type="button" class="btn-read-more">Baca selengkapnya</button>` : ""}
          </div>
          <div class="qa-actions">
            ${
              item.url
                ? `<a class="qa-ext-link" href="${escapeHtml(item.url)}" target="_blank" rel="noopener noreferrer">
                     Buka di islamqa.info (${escapeHtml(item.doc_id)}) ↗
                   </a>`
                : `<span></span>`
            }
            <div class="qa-action-btns">
              <button type="button" class="btn-copy btn-translate-qa">Terjemahkan ke Indonesia</button>
              <button type="button" class="btn-copy btn-copy-qa">Salin Tanya-Jawab</button>
            </div>
          </div>
        </div>
      `;

      const trigger = article.querySelector(".qa-trigger");
      const titleEl = article.querySelector(".qa-title");
      const qEl = article.querySelector(".qa-question-text");
      const ansEl = article.querySelector(".qa-answer-text");
      const readMoreBtn = article.querySelector(".btn-read-more");
      const translateBtn = article.querySelector(".btn-translate-qa");
      let translatedCache = null;
      let pendingPromise = null;
      let showingId = false;

      trigger.addEventListener("click", () => {
        const nowOpen = article.classList.toggle("is-open");
        trigger.setAttribute("aria-expanded", nowOpen ? "true" : "false");
      });

      if (isLongAns && readMoreBtn) {
        readMoreBtn.addEventListener("click", () => {
          if (showingId && translatedCache) return;
          const expanded = ansEl.dataset.expanded === "true";
          ansEl.textContent = expanded ? shortAns : fullAns;
          ansEl.dataset.expanded = expanded ? "false" : "true";
          readMoreBtn.textContent = expanded ? "Baca selengkapnya" : "Ringkas jawaban";
        });
      }

      function applyQaLanguage(useId) {
        showingId = useId;
        if (useId && translatedCache) {
          titleEl.textContent = cleanDisplayText(translatedCache.judul_id);
          qEl.textContent = cleanDisplayText(translatedCache.pertanyaan_id);
          ansEl.textContent = cleanDisplayText(translatedCache.jawaban_id);
          if (readMoreBtn) readMoreBtn.classList.add("hidden");
          translateBtn.textContent = "Lihat Teks Asli (EN)";
          translateBtn.classList.add("is-copied");
        } else {
          titleEl.textContent = cleanDisplayText(item.judul);
          qEl.textContent = cleanDisplayText(item.pertanyaan);
          const expanded = ansEl.dataset.expanded === "true";
          ansEl.textContent = expanded ? fullAns : shortAns;
          if (readMoreBtn) readMoreBtn.classList.remove("hidden");
          translateBtn.textContent = translatedCache ? "Tampilkan Terjemahan (ID)" : "Terjemahkan ke Indonesia";
          translateBtn.classList.remove("is-copied");
        }
      }

      async function ensureTranslated(showAfter = true) {
        if (translatedCache) {
          if (showAfter) applyQaLanguage(true);
          return translatedCache;
        }
        if (pendingPromise) {
          const data = await pendingPromise;
          if (showAfter && data) applyQaLanguage(true);
          return data;
        }
        translateBtn.disabled = true;
        translateBtn.textContent = "Menerjemahkan...";
        pendingPromise = (async () => {
          try {
            const resp = await fetch("/api/translate-qa", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ doc_id: item.doc_id }),
            });
            const data = await resp.json().catch(() => ({}));
            if (!resp.ok) throw new Error(data.detail || "Gagal menerjemahkan");
            translatedCache = data;
            if (showAfter) applyQaLanguage(true);
            return data;
          } catch (err) {
            translateBtn.textContent = "Gagal, coba lagi";
            setTimeout(() => {
              if (!translatedCache) translateBtn.textContent = "Terjemahkan ke Indonesia";
            }, 2200);
            return null;
          } finally {
            translateBtn.disabled = false;
            pendingPromise = null;
          }
        })();
        return pendingPromise;
      }

      translateBtn.addEventListener("click", async () => {
        if (translatedCache) {
          applyQaLanguage(!showingId);
          return;
        }
        await ensureTranslated(true);
      });

      state.qaTranslators.push(ensureTranslated);

      const copyBtn = article.querySelector(".btn-copy-qa");
      copyBtn.addEventListener("click", () => {
        const curTitle = showingId && translatedCache ? translatedCache.judul_id : item.judul;
        const curQ = showingId && translatedCache ? translatedCache.pertanyaan_id : item.pertanyaan;
        const curA = showingId && translatedCache ? translatedCache.jawaban_id : item.jawaban;
        const text = `[${item.source_id}] ${curTitle}\n\nPertanyaan:\n${curQ}\n\nJawaban:\n${curA}\n\nSumber: ${item.url}`;
        copyTextToClipboard(text, copyBtn);
      });

      el.questionsAccordion.appendChild(article);
    });
  }

  async function autoTranslateQuestions(genId) {
    const queue = state.qaTranslators.slice();
    for (const fn of queue) {
      if (state.searchGen !== genId) return;
      await fn(true);
    }
  }

  async function startRagStream(searchData) {
    const genId = state.searchGen;
    if (state.streamController) state.streamController.abort();
    state.streamController = new AbortController();

    el.ragCard.classList.remove("hidden");
    el.ragSpinner.className = "rag-spinner";
    el.ragStatusText.textContent = "Menyusun ringkasan jawaban dari rujukan...";
    el.ragModelBadge.textContent = searchData.llm_model || "";
    el.ragFooter.classList.add("hidden");
    el.ragBody.classList.remove("is-error");

    let accumulated = "";
    let finishedCleanly = false;

    try {
      const resp = await fetch("/api/rag/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: searchData.query,
          lang: searchData.lang,
          translated_query: searchData.translated_query,
          cache_key: searchData.cache_key,
        }),
        signal: state.streamController.signal,
      });

      if (!resp.ok || !resp.body) {
        throw new Error(`Layanan ringkasan mengembalikan status ${resp.status}`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const frames = buffer.split(/\r?\n\r?\n/);
        buffer = frames.pop() || "";

        for (const frame of frames) {
          const lines = frame.split(/\r?\n/);
          for (const line of lines) {
            if (!line.startsWith("data:")) continue;
            const rawJson = line.slice(5).trim();
            if (!rawJson) continue;

            let evt;
            try {
              evt = JSON.parse(rawJson);
            } catch (_) {
              continue;
            }

            if (evt.type === "token") {
              accumulated += evt.text || "";
              el.ragBody.innerHTML = renderAnswerWithCitations(accumulated);
            } else if (evt.type === "done") {
              finishedCleanly = true;
              const finalText = evt.answer || accumulated;
              el.ragBody.innerHTML = renderAnswerWithCitations(finalText);
              el.ragSpinner.className = "rag-spinner is-done";
              el.ragStatusText.textContent = "Ringkasan berbasis rujukan siap";
              el.ragModelBadge.textContent = evt.llm_model || searchData.llm_model || "";

              const validCount = Array.isArray(evt.valid_citations) ? evt.valid_citations.length : 0;
              el.ragCitationBadge.textContent = `Disusun dari ${validCount} rujukan terverifikasi`;
              const llmDesc = evt.llm_label ? `${evt.llm_label} (${evt.llm_model})` : evt.llm_model || "";
              el.ragTimingBadge.textContent = `${llmDesc} · ${evt.elapsed_s ?? "-"} dtk`;
              el.ragFooter.classList.remove("hidden");
            } else if (evt.type === "error") {
              finishedCleanly = true;
              el.ragSpinner.className = "rag-spinner is-error";
              el.ragStatusText.textContent = "Ringkasan AI tidak tersedia";
              el.ragBody.classList.add("is-error");
              el.ragBody.textContent =
                (evt.message || "Gagal menyusun ringkasan AI.") +
                " Anda tetap dapat membaca seluruh ayat Al-Qur'an, hadis, dan tanya-jawab rujukan di bawah ini.";
            }
          }
        }
      }

      if (!finishedCleanly && accumulated.trim()) {
        el.ragSpinner.className = "rag-spinner is-done";
        el.ragStatusText.textContent = "Ringkasan berbasis rujukan selesai";
      }
    } catch (err) {
      if (err.name === "AbortError") return;
      el.ragSpinner.className = "rag-spinner is-error";
      el.ragStatusText.textContent = "Ringkasan AI terputus";
      el.ragBody.classList.add("is-error");
      el.ragBody.textContent =
        `${err.message || "Koneksi ke server ringkasan gagal."} Seluruh rujukan ayat, hadis, dan tanya-jawab tetap tersedia di bawah.`;
    } finally {
      if (searchData.lang === "id" && state.searchGen === genId) {
        autoTranslateQuestions(genId);
      }
    }
  }

  // ------------------------------------------------------------------ Benchmark Slide-Over Drawer
  function openDrawer() {
    el.drawerBackdrop.classList.remove("hidden");
    requestAnimationFrame(() => {
      el.drawerBackdrop.classList.add("is-visible");
      el.benchmarkDrawer.classList.add("is-open");
      el.benchmarkDrawer.setAttribute("aria-hidden", "false");
    });

    if (state.meta) {
      renderDrawerContent(state.meta);
    }
    // Re-fetch so newly generated selected_models.json appears automatically
    fetchMeta();
  }

  function closeDrawer() {
    el.benchmarkDrawer.classList.remove("is-open");
    el.drawerBackdrop.classList.remove("is-visible");
    el.benchmarkDrawer.setAttribute("aria-hidden", "true");
    setTimeout(() => {
      if (!el.benchmarkDrawer.classList.contains("is-open")) {
        el.drawerBackdrop.classList.add("hidden");
      }
    }, 320);
  }

  function renderDrawerContent(meta) {
    if (!meta || !el.drawerBody) return;

    const retList = Array.isArray(meta.retrieval_benchmarks) ? meta.retrieval_benchmarks : [];
    const llmList = Array.isArray(meta.llm_benchmarks) ? meta.llm_benchmarks : [];
    const stats = meta.corpus_stats || {
      total: 48711,
      islamqa: 15750,
      quran: 6236,
      hadith: 26725,
      categories: 11,
      hadith_books: 5,
    };

    const bestRetLabel = meta.best_retriever_label || "Dense (nomic-embed-text-v2-moe)";
    const bestLlmLabel = meta.best_llm_label || meta.best_llm || "llama3.2:3b";
    const bestLlmModel = meta.best_llm || "llama3.2:3b";

    const maxMrrPara = Math.max(0.6, ...retList.map((r) => Number(r.mrr_parafrase || 0)));

    const retCardsHtml = retList
      .map((item) => {
        const mrrPara = Number(item.mrr_parafrase || 0);
        const pctWidth = Math.max(4, Math.min(100, Math.round((mrrPara / maxMrrPara) * 100)));
        const badge = item.is_best ? `<span class="best-tag">#1 Aktif</span>` : "";
        return `
          <div class="bench-item${item.is_best ? " is-best" : ""}">
            <div class="bench-top">
              <div>
                <div class="bench-name">${escapeHtml(item.label)}</div>
                <div class="bench-sub">${escapeHtml(item.type)} · MRR Asli ${Number(item.mrr_asli || 0).toFixed(3)}</div>
              </div>
              ${badge}
            </div>
            <div class="progress-track">
              <div class="progress-fill" style="width: ${pctWidth}%"></div>
            </div>
            <div class="metrics-grid">
              <div class="metric-box">
                <span class="metric-label">MRR Parafrase</span>
                <span class="metric-val">${mrrPara.toFixed(3)}</span>
              </div>
              <div class="metric-box">
                <span class="metric-label">F1@5</span>
                <span class="metric-val">${Number(item.f1_parafrase || 0).toFixed(3)}</span>
              </div>
              <div class="metric-box">
                <span class="metric-label">Latensi</span>
                <span class="metric-val">${Number(item.ms_total_parafrase || 0).toFixed(1)} ms</span>
              </div>
            </div>
            <p class="bench-note">${escapeHtml(item.notes || "")}</p>
          </div>
        `;
      })
      .join("");

    let llmSectionHtml = "";
    if (meta.llm_benchmark_ready && llmList.length > 0) {
      const llmCards = llmList
        .map((item) => {
          const comp = Number(item.composite_score || 0);
          const pctWidth = Math.max(4, Math.min(100, Math.round(comp * 100)));
          const citPct = (Number(item.citation_precision || 0) * 100).toFixed(1);
          const badge = item.is_best ? `<span class="best-tag">#1 Aktif</span>` : `<span class="bench-sub">#${escapeHtml(item.rank)}</span>`;
          return `
            <div class="bench-item${item.is_best ? " is-best" : ""}">
              <div class="bench-top">
                <div>
                  <div class="bench-name">${escapeHtml(item.display_name || item.model)}</div>
                  <div class="bench-sub">${escapeHtml(item.model)} · ${escapeHtml(item.lab || "")} (${escapeHtml(item.params || "")})</div>
                </div>
                ${badge}
              </div>
              <div class="progress-track">
                <div class="progress-fill" style="width: ${pctWidth}%"></div>
              </div>
              <div class="metrics-grid cols-5">
                <div class="metric-box">
                  <span class="metric-label">Composite Score</span>
                  <span class="metric-val">${comp.toFixed(3)}</span>
                </div>
                <div class="metric-box">
                  <span class="metric-label">Validitas Sitasi</span>
                  <span class="metric-val">${citPct}%</span>
                </div>
                <div class="metric-box">
                  <span class="metric-label">Answer Similarity</span>
                  <span class="metric-val">${Number(item.answer_similarity || 0).toFixed(3)}</span>
                </div>
                <div class="metric-box">
                  <span class="metric-label">Faithfulness</span>
                  <span class="metric-val">${Number(item.context_faithfulness || 0).toFixed(3)}</span>
                </div>
                <div class="metric-box">
                  <span class="metric-label">Latensi</span>
                  <span class="metric-val">${Number(item.latency_s || 0).toFixed(1)} dtk</span>
                </div>
              </div>
              <p class="bench-note">${escapeHtml(item.notes || "")}</p>
            </div>
          `;
        })
        .join("");

      llmSectionHtml = `<div class="bench-list">${llmCards}</div>`;
    } else {
      llmSectionHtml = `
        <div class="pending-box">
          <strong>Menunggu hasil benchmark 5 model LLM (<code>outputs/selected_models.json</code>).</strong>
          <p style="margin: 8px 0 0;">
            Evaluasi 5 LLM open-weight sedang diproses atau belum dijalankan. Sementara itu, sistem tetap aktif memakai
            model default <code>${escapeHtml(bestLlmModel)}</code> dan otomatis menampilkan skor lengkap begitu berkas benchmark selesai dibuat.
          </p>
          <button type="button" class="btn-refresh-meta" id="refreshMetaBtn">Muat Ulang Data Benchmark</button>
        </div>
      `;
    }

    el.drawerBody.innerHTML = `
      <section class="drawer-card is-hero">
        <h3 class="drawer-sec-title">Konfigurasi Terbaik Aktif</h3>
        <div class="active-pipeline-flow">
          ${escapeHtml(bestRetLabel)} &nbsp;➔&nbsp; ${escapeHtml(bestLlmLabel)} (${escapeHtml(bestLlmModel)})
        </div>
        <ul class="reason-list">
          <li><strong>Retriever:</strong> ${escapeHtml(meta.best_retriever_reason || "")}</li>
          <li><strong>Generator LLM:</strong> ${escapeHtml(meta.best_llm_reason || "")}</li>
        </ul>
      </section>

      <section class="drawer-card">
        <h3 class="drawer-sec-title">
          <span>1. Evaluasi 5 Model Retrieval</span>
          <span class="bench-sub">50 Soal Uji &amp; 2.000 Dalil</span>
        </h3>
        <div class="bench-list">${retCardsHtml || '<div class="bench-note">Data eval_retrieval_metode.csv tidak tersedia.</div>'}</div>
      </section>

      <section class="drawer-card">
        <h3 class="drawer-sec-title">
          <span>2. Evaluasi 5 Model LLM Generator</span>
          <span class="bench-sub">25 Soal Parafrase (Q26–Q50)</span>
        </h3>
        ${llmSectionHtml}
      </section>

      <section class="drawer-card">
        <h3 class="drawer-sec-title">Cakupan Korpus</h3>
        <div class="corpus-grid">
          <div class="corpus-stat">
            <div class="corpus-stat-num">${formatNumber(stats.total)}</div>
            <div class="corpus-stat-label">Total Dokumen Korpus</div>
          </div>
          <div class="corpus-stat">
            <div class="corpus-stat-num">${formatNumber(stats.islamqa)}</div>
            <div class="corpus-stat-label">Tanya-Jawab IslamQA (${stats.categories || 11} kategori)</div>
          </div>
          <div class="corpus-stat">
            <div class="corpus-stat-num">${formatNumber(stats.quran)}</div>
            <div class="corpus-stat-label">Ayat Al-Qur'an (Uthmani &amp; Sahih Int.)</div>
          </div>
          <div class="corpus-stat">
            <div class="corpus-stat-num">${formatNumber(stats.hadith)}</div>
            <div class="corpus-stat-label">Hadis dari ${stats.hadith_books || 5} Kitab Utama</div>
          </div>
        </div>
      </section>
    `;

    const refreshBtn = document.getElementById("refreshMetaBtn");
    if (refreshBtn) {
      refreshBtn.addEventListener("click", () => {
        refreshBtn.textContent = "Memeriksa...";
        fetchMeta();
      });
    }
  }

  // ------------------------------------------------------------------ Event Bindings
  function initEvents() {
    el.searchForm.addEventListener("submit", (ev) => {
      ev.preventDefault();
      runSearch(el.queryInput.value);
    });

    el.queryInput.addEventListener("input", syncClearButton);
    el.clearBtn.addEventListener("click", resetToHome);

    el.tabBtns.forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    el.filterChips.forEach((chip) => {
      chip.addEventListener("click", () => setDalilFilter(chip.dataset.filter));
    });

    // Event delegation for clickable citation pills inside RAG summary
    el.ragBody.addEventListener("click", (ev) => {
      const pill = ev.target.closest(".cite-pill[data-cite-norm]");
      if (!pill || pill.classList.contains("is-unmatched")) return;
      jumpToCitation(pill.dataset.citeNorm);
    });

    el.openDrawerBtn.addEventListener("click", openDrawer);
    el.closeDrawerBtn.addEventListener("click", closeDrawer);
    el.drawerBackdrop.addEventListener("click", closeDrawer);

    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && el.benchmarkDrawer.classList.contains("is-open")) {
        closeDrawer();
      }
    });

    window.addEventListener("resize", () => {
      if (!el.resultsSection.classList.contains("hidden")) {
        positionTabIndicator();
      }
    });
  }

  // ------------------------------------------------------------------ Boot
  initAmbientLight();
  initEvents();
  fetchMeta();
})();
