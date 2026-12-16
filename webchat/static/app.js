let outputMfs = null;
let chatHistory = [];
let savedTranscript = [];
let currentLang = "ID";
let activeAbortController = null;
let activeTimerInterval = null;
let sandboxHasResult = false;
let sandboxEmptyKey = "sandboxEmptyHint";
let previewSeq = 0;
let serverBmax = 8192;
let welcomeNode = null;
const welcomeAt = new Date();
const dirtyCfg = new Set();

const STORAGE_KEY = "fuzzythink_webchat_state_v1";
const LANG_KEY = "fuzzythink_lang";
const THEME_KEY = "fuzzythink_theme";
const MAX_SAVED_ITEMS = 20;

const $ = (id) => document.getElementById(id);
const fmtY = (v) => Number(v ?? 0).toFixed(3);
const fmtTau = (v) => Number(v ?? 0.075).toFixed(3);
const fmtNum = (n) => Number(n ?? 0).toLocaleString(currentLang === "EN" ? "en-US" : "id-ID");

const TERM_TRANSLATIONS = {
  ID: {
    "Nol": "Nol",
    "Pendek": "Pendek",
    "Sedang": "Sedang",
    "Panjang": "Panjang",
    "Sangat Panjang": "Sangat Panjang",
    "Rendah": "Rendah",
    "Tinggi": "Tinggi",
  },
  EN: {
    "Nol": "Zero",
    "Pendek": "Short",
    "Sedang": "Medium",
    "Panjang": "Long",
    "Sangat Panjang": "Very Long",
    "Rendah": "Low",
    "Tinggi": "High",
  },
};

const I18N = {
  ID: {
    brandSub: "Kontrol Penalaran Adaptif",
    navHome: "Beranda",
    navHistory: "Chat",
    navSandbox: "FIS Sandbox",
    navSettings: "Pengaturan",
    sysStatus: "Status Sistem",
    lastDecision: "Keputusan terakhir",
    lastNone: "Belum ada pertanyaan.",
    statusMock: "Mode Mock Aktif",
    statusOnline: "Backend Aktif",
    statusOffline: "Backend offline",
    healthMock: "Mock CPU",
    healthOnline: "Backend Aktif",
    healthOffline: "Backend offline",
    themeLabel: "Mode Tampilan",
    langLabel: "Bahasa",
    controlModeLabel: "Mode Kontrol:",
    mFT: "FT — FuzzyThink (otomatis)",
    mB1: "B1 — Selalu jawab langsung",
    mB2: "B2 — Selalu berpikir (B = 8192)",
    mB3_512: "B3 — Budget tetap (512)",
    mB3_1024: "B3 — Budget tetap (1024)",
    mB3_2048: "B3 — Budget tetap (2048)",
    mB3_4096: "B3 — Budget tetap (4096)",
    compareLabel: "Bandingkan (B1 vs FT vs B2)",
    heroSubtitle: "Menentukan kapan Qwen3 perlu berpikir dan berapa budget token yang diberikan.",
    welcomeGreeting: "Halo, saya <strong>FuzzyThink</strong>. Setiap pertanyaan dinilai terlebih dahulu oleh FIS Mamdani untuk menentukan apakah Qwen3 perlu berpikir dan berapa budget token yang diberikan.",
    welcomeFollow: "Silakan ajukan pertanyaan.",
    chatTitle: "Chat dengan FuzzyThink",
    clearChat: "Hapus Chat",
    placeholder: "Ketik pesan Anda di sini...",
    quickMathTitle: "Isi contoh soal matematika",
    sendTitle: "Kirim",
    themeTitle: "Ganti tema",
    menuTitle: "Menu",
    closeTitle: "Tutup",
    chipFis: "Cara kerja FIS",
    chipFact: "Fakta: ibu kota Prancis",
    chipSci: "Sains: fotosintesis",
    chipMath: "Soal cerita (GSM8K)",
    chipHard: "Matematika sulit",
    chipCode: "Kode: Dijkstra",
    sandboxTitle: "FIS Sandbox",
    detailBtn: "Detail keputusan FIS →",
    tabInput: "Input",
    tabMembership: "Ambang τ",
    tabHasil: "Hasil",
    sliderC: "C (Kompleksitas)",
    sliderU: "U (Ketidakpastian)",
    sliderR: "R (Risiko Domain)",
    tauLabel: "Ambang berpikir (τ)",
    tauSimNote: "Slider ini hanya untuk simulasi di panel ini dan tidak mengubah ambang di server.",
    sandboxRulesEmpty: "Geser slider C, U, R atau kirim pesan chat untuk melihat aturan Mamdani yang aktif.",
    sandboxEmptyHint: "Belum ada keputusan. Kirim pertanyaan atau geser slider C, U, R untuk melihat hasil FIS.",
    sandboxPreviewFail: "Simulasi FIS tidak tersedia (server tidak merespons).",
    sandboxFromAnswer: "Hasil di bawah berasal dari jawaban terakhir. Geser slider untuk simulasi manual.",
    sandboxManual: "Hasil di bawah berasal dari simulasi slider.",
    sandboxNoFis: "Mode ini tidak memakai FIS. Panel ini hanya simulasi manual dari slider.",
    decisionKicker: "Keputusan Routing",
    thinkingAdaptive: "Berpikir adaptif",
    escalatedDecision: "Dieskalasi ke mode berpikir",
    directAnswer: "Jawab langsung",
    badgeFast: "FT · Jawab langsung",
    badgeAdaptive: "FT · System 2 Adaptif",
    chartTitle: "Kurva Budget & Defuzzifikasi",
    totalTokSuffix: "total tok",
    thinkPrefix: "Berpikir",
    thinkNone: "Berpikir 0 tok",
    cappedPrefix: "terpotong di",
    reasoningTitle: "Jejak Penalaran System 2",
    tokensWord: "token",
    fisDetailSummary: "Detail keputusan FIS",
    noRulesText: "Tidak ada aturan yang dominan.",
    loadingText: "Sedang berpikir...",
    stopBtn: "Hentikan",
    abortedMsg: "Permintaan dihentikan dari browser (GPU mungkin masih menyelesaikan proses yang berjalan).",
    errorCardTitle: "Gagal mendapatkan respons dari backend",
    cardTitleB1: "B1 · Selalu jawab langsung",
    cardTitleFT: "FT · FuzzyThink",
    cardTitleB2: "B2 · Selalu berpikir penuh",
    cardTitleB3: "B3 · Budget tetap",
    statTotalTok: "Total token",
    statThinkTok: "Berpikir",
    statLatency: "Waktu",
    statScore: "Skor y*",
    tokenBarTitle: "Perbandingan Total Token",
    questionLabel: "Pertanyaan",
    settingsTitle: "Pengaturan Backend & Kalibrasi FIS",
    lblBaseUrl: "Base URL (OpenAI-compatible)",
    lblModel: "ID model",
    lblTheta: "Ambang entropi eskalasi (θ)",
    lblBmax: "Budget berpikir maksimum (B_max)",
    lblMock: "Mode mock (CPU saja, tanpa GPU)",
    lblEsc: "Aktifkan eskalasi otomatis System 1 → System 2",
    btnPing: "Cek koneksi",
    btnSave: "Simpan & Terapkan",
  },
  EN: {
    brandSub: "Adaptive Reasoning Controller",
    navHome: "Home",
    navHistory: "Chat",
    navSandbox: "FIS Sandbox",
    navSettings: "Settings",
    sysStatus: "System Status",
    lastDecision: "Last decision",
    lastNone: "No questions yet.",
    statusMock: "Mock Mode Active",
    statusOnline: "Backend Online",
    statusOffline: "Backend offline",
    healthMock: "Mock CPU",
    healthOnline: "Backend Online",
    healthOffline: "Backend offline",
    themeLabel: "Display Mode",
    langLabel: "Language",
    controlModeLabel: "Control Mode:",
    mFT: "FT — FuzzyThink (automatic)",
    mB1: "B1 — Always answer directly",
    mB2: "B2 — Always think (B = 8192)",
    mB3_512: "B3 — Fixed budget (512)",
    mB3_1024: "B3 — Fixed budget (1024)",
    mB3_2048: "B3 — Fixed budget (2048)",
    mB3_4096: "B3 — Fixed budget (4096)",
    compareLabel: "Compare (B1 vs FT vs B2)",
    heroSubtitle: "Decides when Qwen3 should think and how large a token budget it gets.",
    welcomeGreeting: "Hi, I am <strong>FuzzyThink</strong>. Each question is first scored by a Mamdani FIS to decide whether Qwen3 should think and how large a token budget it gets.",
    welcomeFollow: "Ask a question to get started.",
    chatTitle: "Chat with FuzzyThink",
    clearChat: "Clear Chat",
    placeholder: "Type your message here...",
    quickMathTitle: "Fill in a sample math problem",
    sendTitle: "Send",
    themeTitle: "Toggle theme",
    menuTitle: "Menu",
    closeTitle: "Close",
    chipFis: "How the FIS works",
    chipFact: "Fact: capital of France",
    chipSci: "Science: photosynthesis",
    chipMath: "Word problem (GSM8K)",
    chipHard: "Hard math",
    chipCode: "Code: Dijkstra",
    sandboxTitle: "FIS Sandbox",
    detailBtn: "FIS Decision Details →",
    tabInput: "Input",
    tabMembership: "Threshold τ",
    tabHasil: "Result",
    sliderC: "C (Complexity)",
    sliderU: "U (Uncertainty)",
    sliderR: "R (Domain Risk)",
    tauLabel: "Thinking threshold (τ)",
    tauSimNote: "This slider only drives the simulation in this panel and does not change the server threshold.",
    sandboxRulesEmpty: "Move the C, U, R sliders or send a chat message to see the active Mamdani rules.",
    sandboxEmptyHint: "No decision yet. Send a question or move the C, U, R sliders to see the FIS result.",
    sandboxPreviewFail: "FIS simulation unavailable (server not responding).",
    sandboxFromAnswer: "The result below comes from the last answer. Drag the sliders for a manual preview.",
    sandboxManual: "The result below comes from the slider simulation.",
    sandboxNoFis: "This mode does not use FIS. This panel is manual slider simulation only.",
    decisionKicker: "Routing Decision",
    thinkingAdaptive: "Adaptive thinking",
    escalatedDecision: "Escalated to thinking",
    directAnswer: "Direct answer",
    badgeFast: "FT · Direct answer",
    badgeAdaptive: "FT · System 2 Adaptive",
    chartTitle: "Budget & Defuzzification Curve",
    totalTokSuffix: "total tok",
    thinkPrefix: "Thinking",
    thinkNone: "Thinking 0 tok",
    cappedPrefix: "capped at",
    reasoningTitle: "System 2 Reasoning Trace",
    tokensWord: "tokens",
    fisDetailSummary: "FIS Decision Details",
    noRulesText: "No dominant rules.",
    loadingText: "Thinking...",
    stopBtn: "Stop",
    abortedMsg: "Request stopped in browser (GPU may still finish the in-flight job).",
    errorCardTitle: "Failed to get response from backend",
    cardTitleB1: "B1 · Always answer directly",
    cardTitleFT: "FT · FuzzyThink",
    cardTitleB2: "B2 · Always full thinking",
    cardTitleB3: "B3 · Fixed budget",
    statTotalTok: "Total tokens",
    statThinkTok: "Thinking",
    statLatency: "Latency",
    statScore: "Score y*",
    tokenBarTitle: "Total Token Comparison",
    questionLabel: "Prompt",
    settingsTitle: "Backend & FIS Calibration Settings",
    lblBaseUrl: "Base URL (OpenAI-compatible)",
    lblModel: "Model ID",
    lblTheta: "Escalation entropy threshold (θ)",
    lblBmax: "Max thinking budget (B_max)",
    lblMock: "Mock mode (CPU only, no GPU)",
    lblEsc: "Enable automatic System 1 → System 2 escalation",
    btnPing: "Check connection",
    btnSave: "Save & Apply",
  },
};

/* ================= Helper umum ================= */

function t(key) {
  return (I18N[currentLang] && I18N[currentLang][key]) || I18N.ID[key] || key;
}

function translateTerm(term) {
  if (!term) return "";
  const map = TERM_TRANSLATIONS[currentLang] || TERM_TRANSLATIONS.ID;
  return map[term] || term;
}

function translateRuleDescription(desc) {
  if (!desc) return "";
  let out = String(desc);
  const terms = ["Sangat Panjang", "Panjang", "Sedang", "Pendek", "Nol", "Rendah", "Tinggi"];
  for (const rawTerm of terms) {
    const targetTerm = translateTerm(rawTerm);
    const re = new RegExp(`\\b${rawTerm.replace(/\s+/g, "\\s+")}\\b`, "gi");
    out = out.replace(re, targetTerm);
  }
  if (currentLang === "ID") {
    out = out.replace(/\bIF\b/g, "JIKA").replace(/\bAND\b/g, "DAN").replace(/\bTHEN\b/g, "MAKA");
  } else {
    out = out.replace(/\bJIKA\b/gi, "IF").replace(/\bDAN\b/gi, "AND").replace(/\bMAKA\b/gi, "THEN");
  }
  return out;
}

function escHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function stringifyDetail(d) {
  if (d === null || d === undefined) return "";
  if (typeof d === "string") return d;
  try {
    return JSON.stringify(d);
  } catch (_) {
    return String(d);
  }
}

function isEscalated(r) {
  return Boolean(r && (r.escalated || r.mode === "escalated_thinking"));
}

function formatPlainTextHtml(src) {
  const parts = src.split("```");
  if (parts.length === 1) {
    return `<div class="answer-prose">${escHtml(src)}</div>`;
  }
  return parts
    .map((chunk, idx) => {
      if (idx % 2 === 1) {
        const cleaned = chunk.replace(/^[a-zA-Z0-9_+-]*\n/, "");
        return `<pre class="code-block"><code>${escHtml(cleaned)}</code></pre>`;
      }
      if (!chunk) return "";
      return `<div class="answer-prose">${escHtml(chunk)}</div>`;
    })
    .join("");
}

// Urutan penting: display dulu, lalu inline. "$...$" tunggal sengaja ketat (tanpa spasi di
// tepi, tidak diikuti angka) supaya nominal uang seperti "$2 dan $3" tidak dianggap rumus.
const MATH_PATTERNS = [
  { re: /\$\$([\s\S]+?)\$\$/g, display: true },
  { re: /\\\[([\s\S]+?)\\\]/g, display: true },
  { re: /\\\(([\s\S]+?)\\\)/g, display: false },
  { re: /(?<![\\$\w])\$(?![\s$])([^$\n]+?)(?<!\s)\$(?![\d$])/g, display: false },
];

const MARKDOWN_READY = typeof window !== "undefined" && window.marked && window.DOMPurify;
if (MARKDOWN_READY) window.marked.use({ gfm: true, breaks: true });

function renderMathHtml(tex, display, source) {
  if (!window.katex) return escHtml(source);
  try {
    return window.katex.renderToString(tex, { displayMode: display, throwOnError: false });
  } catch (_) {
    return escHtml(source);
  }
}

function formatRichTextHtml(rawText) {
  const src = String(rawText ?? "");
  if (!MARKDOWN_READY) return formatPlainTextHtml(src);

  // 1) Amankan kode supaya isi kode tidak dibaca sebagai rumus.
  const codes = [];
  let text = src.replace(/```[\s\S]*?(?:```|$)|`[^`\n]+`/g, (m) => {
    codes.push(m);
    return `KTXCODE${codes.length - 1}END`;
  });

  // 2) Ambil rumus sebelum Markdown memakan backslash-nya.
  const maths = [];
  for (const { re, display } of MATH_PATTERNS) {
    text = text.replace(re, (m, tex) => {
      maths.push({ tex, display, source: m });
      return `KTXMATH${maths.length - 1}END`;
    });
  }

  // 3) Kembalikan kode, render Markdown, sanitasi, lalu sisipkan rumus hasil KaTeX.
  text = text.replace(/KTXCODE(\d+)END/g, (_, i) => codes[Number(i)]);
  let html;
  try {
    html = window.DOMPurify.sanitize(window.marked.parse(text));
  } catch (_) {
    return formatPlainTextHtml(src);
  }
  html = html.replace(/KTXMATH(\d+)END/g, (_, i) => {
    const m = maths[Number(i)];
    return m ? renderMathHtml(m.tex, m.display, m.source) : "";
  });
  return `<div class="answer-md">${html}</div>`;
}

function formatClock(date) {
  const locale = currentLang === "EN" ? "en-US" : "id-ID";
  return date.toLocaleTimeString(locale, { hour: "2-digit", minute: "2-digit" });
}

function autosizePrompt() {
  const el = $("promptInput");
  if (!el) return;
  el.style.height = "auto";
  el.style.height = Math.min(el.scrollHeight, 90) + "px";
}

/* ================= Status: keputusan terakhir ================= */

function updateStatusLast() {
  const el = $("statusLastBody");
  if (!el) return;
  const r = pickSandboxSource(getLatestAssistantResults());
  if (!r || r.is_error) {
    el.innerHTML = `<span class="muted">${escHtml(t("lastNone"))}</span>`;
    return;
  }
  let head;
  if (r.method === "FT") {
    head = isEscalated(r) ? t("escalatedDecision") : r.mode === "non_thinking" ? t("directAnswer") : t("thinkingAdaptive");
  } else {
    head = getMethodHeading(r.method);
  }
  const parts = [];
  if (r.y_star !== null && r.y_star !== undefined) parts.push(`y* ${fmtY(r.y_star)}`);
  parts.push(`B ${fmtNum(r.budget ?? 0)}`);
  parts.push(`${fmtNum(r.total_tokens ?? 0)} tok`);
  el.innerHTML = `
    <div class="status-last-head">${escHtml(head)}</div>
    <div class="status-last-stats mono">${escHtml(parts.join(" · "))}</div>
  `;
}

/* ================= Riwayat chat ================= */

function updateHistoryCounter() {
  const countEl = $("historyCount");
  if (!countEl) return;
  countEl.textContent = String(savedTranscript.filter((x) => x.type === "user").length);
}

function saveChatState() {
  try {
    let items = savedTranscript.slice(-MAX_SAVED_ITEMS);
    while (items.length && items[0].type !== "user") items = items.slice(1);
    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({ chatHistory: chatHistory.slice(-12), savedTranscript: items })
    );
  } catch (_) {}
}

function restoreChatState() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return;
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed.chatHistory)) chatHistory = parsed.chatHistory;
    if (Array.isArray(parsed.savedTranscript)) savedTranscript = parsed.savedTranscript;
  } catch (_) {
    chatHistory = [];
    savedTranscript = [];
  }
}

function getLatestAssistantResults() {
  for (let i = savedTranscript.length - 1; i >= 0; i--) {
    const item = savedTranscript[i];
    if (item && item.type === "assistant" && Array.isArray(item.results) && item.results.length > 0) {
      return item.results;
    }
  }
  return null;
}

function pickSandboxSource(results) {
  if (!results) return null;
  return (
    results.find((x) => !x.is_error && x.method === "FT" && x.fis && x.c != null) ||
    results.find((x) => !x.is_error) ||
    results[0]
  );
}

function updateWelcomeBubbleLanguage() {
  if (!welcomeNode) return;
  const ps = welcomeNode.querySelectorAll(".bubble-content p");
  if (ps[0]) ps[0].innerHTML = t("welcomeGreeting");
  if (ps[1]) {
    ps[1].innerHTML = `${escHtml(t("welcomeFollow"))} <span class="msg-time" id="welcomeTime">${escHtml(formatClock(welcomeAt))}</span>`;
  }
}

function getMethodHeading(method) {
  const m = String(method || "");
  if (m === "B1") return t("cardTitleB1");
  if (m === "FT") return t("cardTitleFT");
  if (m === "B2") return t("cardTitleB2");
  if (m.startsWith("B3")) {
    const n = m.split("_")[1];
    return n ? `${t("cardTitleB3")} (${fmtNum(n)})` : t("cardTitleB3");
  }
  return m || "Model";
}

function renderCompareHeaderBlock(queryText, results) {
  const valid = (results || []).filter((r) => !r.is_error);
  const maxTok = Math.max(1, ...valid.map((r) => Number(r.total_tokens ?? 0)));

  const barItems = valid
    .map((r) => {
      const tok = Number(r.total_tokens ?? 0);
      const pct = Math.max(4, Math.min(100, Math.round((tok / maxTok) * 100)));
      const m = String(r.method || "");
      const colorClass = m === "FT" ? "bar-ft" : m === "B2" ? "bar-b2" : m.startsWith("B3") ? "bar-b3" : "bar-b1";
      return `
        <div class="tok-bar-row">
          <span class="tok-bar-label mono">${escHtml(r.method)}</span>
          <div class="tok-bar-track">
            <div class="tok-bar-fill ${colorClass}" style="width:${pct}%;"></div>
          </div>
          <span class="tok-bar-val mono">${fmtNum(tok)}</span>
        </div>
      `;
    })
    .join("");

  return `
    <div class="compare-header-block">
      ${queryText ? `<div class="compare-question-banner wrap-any"><strong>${escHtml(t("questionLabel"))}:</strong> ${escHtml(queryText)}</div>` : ""}
      ${barItems ? `
        <div class="compare-token-bars">
          <div class="small muted tok-bar-heading">${escHtml(t("tokenBarTitle"))}</div>
          <div class="tok-bar-grid">${barItems}</div>
        </div>
      ` : ""}
    </div>
  `;
}

function renderTranscriptToDom() {
  const messages = $("messages");
  messages.innerHTML = "";
  if (welcomeNode) {
    messages.appendChild(welcomeNode);
    updateWelcomeBubbleLanguage();
  }

  for (let i = 0; i < savedTranscript.length; i++) {
    const item = savedTranscript[i];
    if (item.type !== "assistant" || !Array.isArray(item.results)) continue;
    const prev = i > 0 ? savedTranscript[i - 1] : null;
    const qText = prev && prev.type === "user" ? prev.text : "";

    if (item.results.length > 1) {
      const wrap = document.createElement("div");
      wrap.className = "compare-bundle";
      wrap.innerHTML = `
        ${renderCompareHeaderBlock(qText, item.results)}
        <div class="compare-grid">${item.results.map((r) => renderAssistantCard(r, true)).join("")}</div>
      `;
      messages.appendChild(wrap);
    } else if (item.results[0]) {
      if (qText) {
        const userEl = document.createElement("div");
        userEl.className = "msg-user";
        userEl.textContent = qText;
        messages.appendChild(userEl);
      }
      const wrap = document.createElement("div");
      wrap.innerHTML = renderAssistantCard(item.results[0], false);
      messages.appendChild(wrap.firstElementChild);
    }
  }

  updateHistoryCounter();
  updateStatusLast();
  messages.scrollTop = messages.scrollHeight;
}

function buildLocalFallbackResult(query, method) {
  if (method === "B1") {
    return {
      method: "B1",
      mode: "non_thinking",
      c: null,
      u: null,
      r: null,
      y_star: null,
      budget: 0,
      think_tokens: 0,
      total_tokens: 48,
      latency_s: 0.12,
      budget_forced: false,
      thinking: "",
      answer: `[Mock B1 /no_think] Quick direct reply without FIS for: ${query}`,
      fis: null,
    };
  }
  return {
    method,
    mode: "non_thinking",
    c: null,
    u: null,
    r: null,
    y_star: null,
    budget: 0,
    think_tokens: 0,
    total_tokens: 0,
    latency_s: 0,
    budget_forced: false,
    thinking: "",
    is_error: true,
    error_detail: `${t("errorCardTitle")} (${query.slice(0, 80)})`,
    answer: "",
    fis: null,
  };
}

/* ================= Grafik FIS ================= */

function renderBudgetLegendHtml() {
  const levels = ["Nol", "Pendek", "Sedang", "Panjang", "Sangat Panjang"];
  const colors = ["#38bdf8", "#34d399", "#fbbf24", "#fb923c", "#c084fc"];
  return levels
    .map(
      (lvl, idx) =>
        `<span style="display:inline-flex;align-items:center;gap:4px;"><i style="display:inline-block;width:7px;height:7px;border-radius:50%;background:${colors[idx]};"></i>${escHtml(translateTerm(lvl))}</span>`
    )
    .join("");
}

function renderDefuzzSvg(fis, mfs, compact = false) {
  const w = 320, h = 132, padL = 26, padR = 10, padT = 20, padB = 20;
  const pw = w - padL - padR, ph = h - padT - padB;
  const sx = (y) => padL + Math.min(1, Math.max(0, y)) * pw;
  const sy = (mu) => padT + (1 - Math.min(1, Math.max(0, mu))) * ph;

  const termColors = {
    "Nol": "#38bdf8",
    "Pendek": "#34d399",
    "Sedang": "#fbbf24",
    "Panjang": "#fb923c",
    "Sangat Panjang": "#c084fc",
    "Zero": "#38bdf8",
    "Short": "#34d399",
    "Medium": "#fbbf24",
    "Long": "#fb923c",
    "Very Long": "#c084fc",
  };

  let paths = "";
  if (mfs && mfs.y && mfs.terms) {
    for (const [term, vals] of Object.entries(mfs.terms)) {
      const pts = mfs.y.map((yv, i) => `${sx(yv).toFixed(1)},${sy(vals[i]).toFixed(1)}`).join(" ");
      const strokeCol = termColors[term] || termColors[translateTerm(term)] || "#818cf8";
      paths += `<polyline fill="none" stroke="${strokeCol}" stroke-opacity="0.75" stroke-width="1.4" points="${pts}" />`;
    }
  } else {
    paths = `
      <polyline fill="none" stroke="#38bdf8" stroke-width="1.4" points="${sx(0)},${sy(1)} ${sx(0.1)},${sy(0)}" />
      <polyline fill="none" stroke="#34d399" stroke-width="1.4" points="${sx(0.05)},${sy(0)} ${sx(0.2)},${sy(1)} ${sx(0.35)},${sy(0)}" />
      <polyline fill="none" stroke="#fbbf24" stroke-width="1.4" points="${sx(0.25)},${sy(0)} ${sx(0.45)},${sy(1)} ${sx(0.65)},${sy(0)}" />
      <polyline fill="none" stroke="#fb923c" stroke-width="1.4" points="${sx(0.55)},${sy(0)} ${sx(0.75)},${sy(1)} ${sx(0.9)},${sy(0)}" />
      <polyline fill="none" stroke="#c084fc" stroke-width="1.4" points="${sx(0.8)},${sy(0)} ${sx(1.0)},${sy(1)}" />
    `;
  }

  let aggPoly = "";
  if (fis && fis.curve && fis.curve.y) {
    const cy = fis.curve.y, cm = fis.curve.mu_agg;
    const pts = [`${sx(0).toFixed(1)},${sy(0).toFixed(1)}`]
      .concat(cy.map((yv, i) => `${sx(yv).toFixed(1)},${sy(cm[i]).toFixed(1)}`))
      .concat([`${sx(1).toFixed(1)},${sy(0).toFixed(1)}`])
      .join(" ");
    aggPoly = `<polygon class="fis-agg" points="${pts}" fill-opacity="0.24" stroke-width="1.4" />`;
  }

  const tauVal = fis?.tau ?? 0.075;
  const yStarVal = fis?.y_star ?? 0;
  const tauX = Number(sx(tauVal).toFixed(1));
  const yStarX = Number(sx(yStarVal).toFixed(1));

  const tauLabelX = Math.min(w - 42, Math.max(padL + 2, tauX - 16));
  const yLabelRawX = Math.abs(yStarX - tauX) < 44 ? yStarX + 4 : yStarX - 20;
  const yLabelX = Math.min(w - 48, Math.max(padL + 2, yLabelRawX));
  const yLabelY = yStarVal > 0.55 ? padT + 28 : padT + 17;

  const wrapClass = compact ? "fis-svg chat-fis-svg" : "fis-svg";

  return `
    <svg class="${wrapClass}" viewBox="0 0 ${w} ${h}">
      <line class="fis-axis" x1="${padL}" y1="${sy(0)}" x2="${w - padR}" y2="${sy(0)}" stroke-width="1" />
      <line class="fis-axis" x1="${padL}" y1="${padT}" x2="${padL}" y2="${sy(0)}" stroke-width="1" />
      ${paths}
      ${aggPoly}
      <line class="fis-tau-line" x1="${tauX}" y1="${padT}" x2="${tauX}" y2="${sy(0)}" stroke-dasharray="3,2" stroke-width="1.1" />
      <rect class="fis-label-bg" x="${tauLabelX - 2}" y="${padT - 14}" width="40" height="11" rx="2" />
      <text class="fis-tau-text" x="${tauLabelX}" y="${padT - 5.5}" font-size="8">τ=${fmtTau(tauVal)}</text>

      <line class="fis-ystar-line" x1="${yStarX}" y1="${padT}" x2="${yStarX}" y2="${sy(0)}" stroke-width="1.5" />
      <circle class="fis-ystar-dot" cx="${yStarX}" cy="${sy(0)}" r="2.4" />
      <rect class="fis-label-bg" x="${yLabelX - 2}" y="${yLabelY - 8.5}" width="44" height="11" rx="2" />
      <text class="fis-ystar-text" x="${yLabelX}" y="${yLabelY}" font-size="8">y*=${fmtY(yStarVal)}</text>

      <g class="fis-tick" font-size="7.5">
        <text x="4" y="${padT + 4}">1.0</text>
        <text x="4" y="${sy(0.5) + 3}">0.5</text>
        <text x="4" y="${sy(0)}">0.0</text>
        <text x="${padL - 4}" y="${h - 5}">0.0</text>
        <text x="${sx(0.25) - 8}" y="${h - 5}">0.25</text>
        <text x="${sx(0.5) - 8}" y="${h - 5}">0.50</text>
        <text x="${sx(0.75) - 8}" y="${h - 5}">0.75</text>
        <text x="${w - padR - 11}" y="${h - 5}">1.0</text>
      </g>
    </svg>
  `;
}

function levelHint(val) {
  const n = Number(val ?? 0);
  if (currentLang === "EN") {
    if (n < 0.34) return "Low";
    if (n < 0.67) return "Medium";
    return "High";
  }
  if (n < 0.34) return "Rendah";
  if (n < 0.67) return "Sedang";
  return "Tinggi";
}

/* ================= Panel FIS Sandbox ================= */

function setSandboxNote(text) {
  const el = $("sandboxNote");
  if (el) el.textContent = text || "";
}

function setSandboxDimmed(dimmed) {
  const opacityVal = dimmed ? "0.6" : "1";
  const decisionCard = $("decisionCard");
  const chartBox = document.querySelector("#sandboxPanel .chart-box");
  const rulesList = $("sandboxRulesList");
  if (decisionCard) decisionCard.style.opacity = opacityVal;
  if (chartBox) chartBox.style.opacity = opacityVal;
  if (rulesList) rulesList.style.opacity = opacityVal;
}

function setSandboxEmpty(empty, hintKey = "sandboxEmptyHint") {
  sandboxHasResult = !empty;
  const panel = $("sandboxPanel");
  if (panel) panel.classList.toggle("sandbox-empty", empty);
  if (empty) {
    sandboxEmptyKey = hintKey;
    const hintEl = $("sandboxEmptyText");
    if (hintEl) hintEl.textContent = t(sandboxEmptyKey);
    setSandboxNote("");
    setSandboxDimmed(false);
    const rules = $("sandboxRulesList");
    if (rules) rules.innerHTML = `<div class="small muted">${escHtml(t("sandboxRulesEmpty"))}</div>`;
  }
}

function updateSandboxDisplay(c, u, r, fis, exactYStar = null, mode = "") {
  $("sbC").value = Number(c).toFixed(2);
  $("sbU").value = Number(u).toFixed(2);
  $("sbR").value = Number(r).toFixed(2);
  $("sbCVal").textContent = Number(c).toFixed(2);
  $("sbUVal").textContent = Number(u).toFixed(2);
  $("sbRVal").textContent = Number(r).toFixed(2);

  const legendEl = document.querySelector(".chart-legend");
  if (legendEl) legendEl.innerHTML = renderBudgetLegendHtml();

  if (!fis) return;

  setSandboxEmpty(false);
  setSandboxDimmed(false);

  const displayFis = exactYStar !== null && exactYStar !== undefined
    ? { ...fis, y_star: exactYStar }
    : fis;

  $("sandboxSvgWrap").innerHTML = renderDefuzzSvg(displayFis, outputMfs, false);
  const card = $("decisionCard");
  const title = $("decisionTitle");
  const summary = $("sandboxSummary");
  const yStr = fmtY(displayFis.y_star);
  const tauStr = fmtTau(displayFis.tau);

  if (mode === "escalated_thinking") {
    card.classList.remove("fast-mode");
    title.textContent = `${t("escalatedDecision")} · y* ${yStr} ≥ τ ${tauStr}`;
    summary.textContent = `System 1 → System 2 · Budget B=${fmtNum(displayFis.budget)} tok`;
  } else if (displayFis.should_think) {
    card.classList.remove("fast-mode");
    title.textContent = `System 2 · y* ${yStr} ≥ τ ${tauStr}`;
    summary.textContent = `${t("thinkingAdaptive")} · Budget B=${fmtNum(displayFis.budget)} tok`;
  } else {
    card.classList.add("fast-mode");
    title.textContent = `${t("directAnswer")}, y* ${yStr} < τ ${tauStr}`;
    summary.textContent = `System 1 Fast · Budget B=0 tok`;
  }

  const rulesContainer = $("sandboxRulesList");
  const fired = displayFis.fired_rules || [];
  rulesContainer.innerHTML = fired.length
    ? fired.slice(0, 5).map((rl) => `
        <div class="rule-row rule-row-sandbox">
          <span class="wrap-any">${escHtml(translateRuleDescription(rl.description))}</span>
          <strong class="rule-alpha mono">α=${Number(rl.alpha).toFixed(2)}</strong>
        </div>
      `).join("")
    : `<div class="small muted">${escHtml(t("noRulesText"))}</div>`;
}

function syncSandboxFromAnswer(r) {
  if (!r || r.is_error) return;
  const hasFis = Boolean(r.fis && r.c != null);

  if (!hasFis) {
    if (sandboxHasResult) {
      setSandboxNote(t("sandboxNoFis"));
      setSandboxDimmed(true);
    } else {
      setSandboxEmpty(true, "sandboxNoFis");
    }
    return;
  }

  const exactY = r.y_star !== null && r.y_star !== undefined ? Number(r.y_star) : null;
  const mode = isEscalated(r) ? "escalated_thinking" : (r.mode || "");
  updateSandboxDisplay(r.c, r.u, r.r, r.fis, exactY, mode);
  setSandboxNote(t("sandboxFromAnswer"));
}

async function updateSandbox() {
  const seq = ++previewSeq;
  const c = parseFloat($("sbC").value);
  const u = parseFloat($("sbU").value);
  const r = parseFloat($("sbR").value);
  const tau = parseFloat($("tauSlider").value);
  const bMax = serverBmax;

  $("sbCVal").textContent = c.toFixed(2);
  $("sbUVal").textContent = u.toFixed(2);
  $("sbRVal").textContent = r.toFixed(2);

  try {
    const { ok, data } = await safeJsonFetch("/api/fis/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ c, u, r, tau, b_max: bMax }),
    });
    if (seq !== previewSeq) return;
    if (!ok || !data || !data.fis) throw new Error("FIS preview unavailable");

    outputMfs = data.output_mfs;
    updateSandboxDisplay(c, u, r, data.fis);
    setSandboxNote(t("sandboxManual"));
  } catch (_) {
    if (seq !== previewSeq) return;
    setSandboxEmpty(true, "sandboxPreviewFail");
  }
}

/* ================= Kartu jawaban ================= */

function modeBadge(r) {
  if (r.is_error) return `<span class="badge err">Error</span>`;
  if (r.method !== "FT") return `<span class="badge blue">${escHtml(getMethodHeading(r.method))}</span>`;
  if (isEscalated(r)) return `<span class="badge warn">${escHtml(t("escalatedDecision"))}</span>`;
  if (r.mode === "non_thinking") return `<span class="badge ok">${escHtml(t("badgeFast"))}</span>`;
  return `<span class="badge purple">${escHtml(t("badgeAdaptive"))}</span>`;
}

function curCell(label, val, color) {
  const v = Number(val ?? 0);
  const pct = Math.round(Math.min(1, Math.max(0, v)) * 100);
  return `
    <div class="cur-cell">
      <div class="cur-cell-val mono">${label} <strong>${v.toFixed(2)}</strong></div>
      <div class="cur-cell-hint muted">${escHtml(levelHint(v))}</div>
      <div class="cur-cell-track">
        <div class="cur-cell-fill" style="width:${pct}%;background:${color};"></div>
      </div>
    </div>
  `;
}

function renderCurBars(r) {
  if (r.c === null || r.c === undefined) return "";
  return `
    <div class="cur-inline-strip">
      ${curCell("C", r.c, "#38bdf8")}
      ${curCell("U", r.u, "#fbbf24")}
      ${curCell("R", r.r, "#c084fc")}
    </div>
  `;
}

function renderCompareStatsGrid(r) {
  const cappedNote = r.budget_forced ? ` (${t("cappedPrefix")} ${fmtNum(r.think_tokens)})` : "";
  const thinkText = r.budget > 0
    ? `${fmtNum(r.think_tokens)}/${fmtNum(r.budget)}${cappedNote}`
    : `0`;
  const yText = r.y_star !== null && r.y_star !== undefined ? fmtY(r.y_star) : "—";

  return `
    <div class="compare-stats-grid">
      <div class="compare-stat-cell">
        <span class="compare-stat-lbl">${escHtml(t("statTotalTok"))}</span>
        <strong class="compare-stat-val mono">${fmtNum(r.total_tokens)}</strong>
      </div>
      <div class="compare-stat-cell">
        <span class="compare-stat-lbl">${escHtml(t("statThinkTok"))}</span>
        <strong class="compare-stat-val mono">${escHtml(thinkText)}</strong>
      </div>
      <div class="compare-stat-cell">
        <span class="compare-stat-lbl">${escHtml(t("statLatency"))}</span>
        <strong class="compare-stat-val mono">${Number(r.latency_s).toFixed(2)}s</strong>
      </div>
      <div class="compare-stat-cell">
        <span class="compare-stat-lbl">${escHtml(t("statScore"))}</span>
        <strong class="compare-stat-val mono">${escHtml(yText)}</strong>
      </div>
    </div>
  `;
}

function renderAssistantCard(r, isCompareCard = false) {
  if (r.is_error) {
    return `
      <div class="msg-assistant msg-error-card">
        <div class="compare-card-title">${escHtml(getMethodHeading(r.method))}</div>
        <div class="msg-meta">
          <span class="badge err">Error</span>
          ${r.status_code ? `<span class="badge err mono">HTTP ${escHtml(r.status_code)}</span>` : ""}
        </div>
        <div class="answer-body wrap-any">${escHtml(r.error_detail || r.answer || t("errorCardTitle"))}</div>
      </div>
    `;
  }

  const cappedNote = r.budget_forced ? ` · ${t("cappedPrefix")} ${fmtNum(r.think_tokens)}` : "";
  const budgetPill = r.budget > 0
    ? `<span class="badge mono">${escHtml(t("thinkPrefix"))} ${fmtNum(r.think_tokens)}/${fmtNum(r.budget)} tok${escHtml(cappedNote)}</span>`
    : `<span class="badge mono">${escHtml(t("thinkNone"))}</span>`;
  const yPill = r.y_star !== null && r.y_star !== undefined
    ? `<span class="badge mono">y*=${fmtY(r.y_star)}</span>`
    : "";

  let thinkBlock = "";
  if (r.thinking) {
    thinkBlock = `
      <details>
        <summary>${escHtml(t("reasoningTitle"))} (${fmtNum(r.think_tokens)} ${escHtml(t("tokensWord"))})</summary>
        <pre class="trace-pre">${escHtml(r.thinking)}</pre>
      </details>
    `;
  }

  let fisBlock = "";
  if (r.fis) {
    const rulesHtml = (r.fis.fired_rules || []).slice(0, 5).map((rule) => `
      <div class="rule-row rule-row-chat mono">
        <span class="wrap-any">${escHtml(translateRuleDescription(rule.description))}</span>
        <span class="rule-alpha">&alpha;=${Number(rule.alpha).toFixed(2)}</span>
      </div>
    `).join("");

    fisBlock = `
      <details>
        <summary>${escHtml(t("fisDetailSummary"))} (B=${fmtNum(r.budget)})</summary>
        <div class="chat-fis-svg-wrap" style="margin-top:8px;">
          ${renderDefuzzSvg(r.fis, outputMfs, true)}
          <div style="margin-top:8px;">${rulesHtml}</div>
        </div>
      </details>
    `;
  }

  const topBlock = isCompareCard
    ? `
      <div class="compare-card-title">${escHtml(getMethodHeading(r.method))}</div>
      ${r.method === "FT" ? `<div class="msg-meta">${modeBadge(r)}</div>` : ""}
      ${renderCompareStatsGrid(r)}
    `
    : `
      <div class="msg-meta">
        ${modeBadge(r)}
        <span class="badge mono">${fmtNum(r.total_tokens)} ${escHtml(t("totalTokSuffix"))}</span>
        ${budgetPill}
        ${yPill}
        <span class="badge mono">${Number(r.latency_s).toFixed(2)}s</span>
      </div>
    `;

  return `
    <div class="msg-assistant">
      ${topBlock}
      ${renderCurBars(r)}
      ${thinkBlock}
      <div class="answer-body">${formatRichTextHtml(r.answer)}</div>
      ${fisBlock}
    </div>
  `;
}

/* ================= Bahasa ================= */

function applyI18n() {
  const dict = I18N[currentLang] || I18N.ID;

  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    const v = dict[key] ?? I18N.ID[key];
    if (v !== undefined) el.textContent = v;
  });
  document.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
    const key = el.getAttribute("data-i18n-placeholder");
    const v = dict[key] ?? I18N.ID[key];
    if (v !== undefined) el.placeholder = v;
  });
  document.querySelectorAll("[data-i18n-title]").forEach((el) => {
    const key = el.getAttribute("data-i18n-title");
    const v = dict[key] ?? I18N.ID[key];
    if (v !== undefined) {
      el.title = v;
      el.setAttribute("aria-label", v);
    }
  });

  const legendEl = document.querySelector(".chart-legend");
  if (legendEl) legendEl.innerHTML = renderBudgetLegendHtml();

  const hintEl = $("sandboxEmptyText");
  if (hintEl) hintEl.textContent = t(sandboxEmptyKey);

  updateWelcomeBubbleLanguage();
  updateStatusLast();
}

function applyLanguage(langCode) {
  currentLang = langCode === "EN" ? "EN" : "ID";
  try {
    localStorage.setItem(LANG_KEY, currentLang);
  } catch (_) {}
  applyI18n();

  if (savedTranscript.length > 0) {
    renderTranscriptToDom();
    const target = pickSandboxSource(getLatestAssistantResults());
    if (target) syncSandboxFromAnswer(target);
  } else if (sandboxHasResult) {
    updateSandbox();
  } else {
    setSandboxEmpty(true, sandboxEmptyKey);
  }
  updateHistoryCounter();
  refreshHealth();
}

/* ================= Backend ================= */

async function safeJsonFetch(url, options) {
  const res = await fetch(url, options);
  const rawText = await res.text();
  let parsed = null;
  if (rawText && rawText.trim()) {
    try {
      parsed = JSON.parse(rawText);
    } catch (_) {
      parsed = null;
    }
  }
  return { ok: res.ok, status: res.status, data: parsed, rawText };
}

async function refreshHealth() {
  const badge = $("healthBadge");
  const topDot = $("healthDot");
  const sideDot = $("sidebarDot");
  const sideText = $("sidebarStatusText");

  try {
    const { ok, data } = await safeJsonFetch("/api/health");
    if (!ok || !data || typeof data !== "object") throw new Error("Invalid health response");
    if (data.configured_model) $("modelPill").textContent = data.configured_model;
    if (data.version) $("appVersion").textContent = `v${data.version}`;

    if (data.mock_mode) {
      badge.textContent = t("healthMock");
      topDot.style.background = "#fbbf24";
      sideDot.className = "status-dot warn";
      sideText.textContent = t("statusMock");
    } else if (data.backend_ok) {
      badge.textContent = t("healthOnline");
      topDot.style.background = "#10b981";
      sideDot.className = "status-dot";
      sideText.textContent = t("statusOnline");
    } else {
      badge.textContent = t("healthOffline");
      topDot.style.background = "#ef4444";
      sideDot.className = "status-dot err";
      sideText.textContent = t("statusOffline");
    }
  } catch (_) {
    badge.textContent = t("healthOffline");
    topDot.style.background = "#ef4444";
    sideDot.className = "status-dot err";
    sideText.textContent = t("statusOffline");
  }
}

async function loadConfig() {
  try {
    const { ok, data: cfg } = await safeJsonFetch("/api/config");
    if (ok && cfg && typeof cfg === "object") {
      outputMfs = cfg.output_mfs ?? null;
      if (cfg.base_url) $("baseUrlInput").value = cfg.base_url;
      if (cfg.model) $("modelInput").value = cfg.model;
      if (typeof cfg.mock_mode === "boolean") $("mockToggle").checked = cfg.mock_mode;
      if (cfg.calibration) {
        if (cfg.calibration.tau !== undefined) {
          const tauSlider = $("tauSlider");
          tauSlider.step = "0.005";
          tauSlider.value = cfg.calibration.tau;
          $("tauVal").textContent = fmtTau(cfg.calibration.tau);
        }
        if (cfg.calibration.theta !== undefined) {
          $("thetaInput").value = Number(cfg.calibration.theta).toFixed(3);
        }
        if (cfg.calibration.b_max !== undefined) {
          serverBmax = Number(cfg.calibration.b_max) || serverBmax;
          $("bmaxInput").value = cfg.calibration.b_max;
        }
      }
      if (typeof cfg.enable_escalation === "boolean") {
        $("escToggle").checked = cfg.enable_escalation;
      }
    }
  } catch (_) {}
  dirtyCfg.clear();
  await refreshHealth();

  // Grafik di riwayat chat perlu kurva MF asli, jadi gambar ulang setelah config masuk.
  if (savedTranscript.length > 0) {
    renderTranscriptToDom();
    const target = pickSandboxSource(getLatestAssistantResults());
    if (target) syncSandboxFromAnswer(target);
  }
}

// Hanya field yang benar-benar diubah user yang dikirim ke server.
async function saveConfig() {
  const allValues = {
    base_url: () => $("baseUrlInput").value.trim(),
    model: () => $("modelInput").value.trim(),
    mock_mode: () => $("mockToggle").checked,
    theta: () => parseFloat($("thetaInput").value),
    b_max: () => parseInt($("bmaxInput").value, 10),
    enable_escalation: () => $("escToggle").checked,
  };

  const body = {};
  dirtyCfg.forEach((key) => {
    if (allValues[key]) body[key] = allValues[key]();
  });

  if (Object.keys(body).length > 0) {
    try {
      const { ok, data: cfg } = await safeJsonFetch("/api/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (ok && cfg && cfg.output_mfs) {
        outputMfs = cfg.output_mfs;
        if (cfg.calibration && cfg.calibration.b_max !== undefined) {
          serverBmax = Number(cfg.calibration.b_max) || serverBmax;
        }
        dirtyCfg.clear();
        if (sandboxHasResult) updateSandbox();
      }
    } catch (_) {}
  }

  $("settingsModal").classList.remove("open");
  await refreshHealth();
}

/* ================= Kirim pertanyaan ================= */

function clearLoadingState() {
  if (activeTimerInterval) {
    clearInterval(activeTimerInterval);
    activeTimerInterval = null;
  }
  activeAbortController = null;
  const sendBtn = $("sendBtn");
  if (sendBtn) sendBtn.disabled = false;
}

async function sendQuery(textOverride) {
  if (activeAbortController) return;

  const input = $("promptInput");
  const query = (textOverride ?? input.value).trim();
  if (!query) return;
  input.value = "";
  autosizePrompt();

  const compare = $("compareToggle").checked;
  const method = $("methodSelect").value;
  const isMock = $("mockToggle").checked;

  const messages = $("messages");
  let userEl = null;
  if (!compare) {
    userEl = document.createElement("div");
    userEl.className = "msg-user";
    userEl.textContent = query;
    messages.appendChild(userEl);
  }

  savedTranscript.push({ type: "user", text: query });
  updateHistoryCounter();
  saveChatState();

  const loadingEl = document.createElement("div");
  loadingEl.className = "msg-assistant loading-card";
  loadingEl.innerHTML = `
    <div class="loading-row">
      <span class="loading-spinner" aria-hidden="true"></span>
      <span class="loading-label">${escHtml(t("loadingText"))}</span>
      <span class="badge mono" id="loadingStopwatch">0.0s</span>
      <button type="button" class="btn-outline-sm" id="stopRequestBtn">${escHtml(t("stopBtn"))}</button>
    </div>
  `;
  messages.appendChild(loadingEl);
  messages.scrollTop = messages.scrollHeight;

  const sendBtn = $("sendBtn");
  sendBtn.disabled = true;

  const controller = new AbortController();
  activeAbortController = controller;
  const startTime = performance.now();

  activeTimerInterval = setInterval(() => {
    const sw = $("loadingStopwatch");
    if (sw) sw.textContent = `${((performance.now() - startTime) / 1000).toFixed(1)}s`;
  }, 100);

  const stopBtn = $("stopRequestBtn");
  if (stopBtn) stopBtn.addEventListener("click", () => controller.abort());

  const requestedMethods = compare ? ["B1", "FT", "B2"] : [method];
  const errorResults = (extra) => requestedMethods.map((m) => ({ method: m, is_error: true, ...extra }));

  const payload = {
    query,
    method,
    compare_methods: compare ? requestedMethods : null,
    history: compare ? null : chatHistory.slice(-6),
    use_mock: isMock,
  };

  let activeResults = null;

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });

    const rawText = await res.text();
    let parsed = null;
    if (rawText && rawText.trim()) {
      try {
        parsed = JSON.parse(rawText);
      } catch (_) {
        parsed = null;
      }
    }

    if (res.ok && parsed && Array.isArray(parsed.results) && parsed.results.length > 0) {
      activeResults = parsed.results;
    } else {
      const detailMsg =
        stringifyDetail(parsed && (parsed.detail || parsed.error || parsed.message)) ||
        (rawText && rawText.trim().slice(0, 300)) ||
        `HTTP ${res.status}`;

      if (isMock && res.status === 404) {
        activeResults = requestedMethods.map((m) => buildLocalFallbackResult(query, m));
      } else {
        activeResults = errorResults({ status_code: res.status, error_detail: detailMsg });
      }
    }
  } catch (err) {
    if (err && err.name === "AbortError") {
      activeResults = errorResults({ error_detail: t("abortedMsg") });
    } else if (isMock) {
      activeResults = requestedMethods.map((m) => buildLocalFallbackResult(query, m));
    } else {
      activeResults = errorResults({ error_detail: (err && err.message) || t("errorCardTitle") });
    }
  } finally {
    clearLoadingState();

    if (Array.isArray(activeResults) && activeResults.length > 0) {
      if (activeResults.length > 1) {
        loadingEl.outerHTML = `
          <div class="compare-bundle">
            ${renderCompareHeaderBlock(query, activeResults)}
            <div class="compare-grid">${activeResults.map((r) => renderAssistantCard(r, true)).join("")}</div>
          </div>
        `;
      } else {
        if (!userEl) {
          const fallbackUser = document.createElement("div");
          fallbackUser.className = "msg-user";
          fallbackUser.textContent = query;
          loadingEl.parentNode.insertBefore(fallbackUser, loadingEl);
        }
        loadingEl.outerHTML = renderAssistantCard(activeResults[0], false);
      }

      const primaryRes = pickSandboxSource(activeResults);
      syncSandboxFromAnswer(primaryRes);

      if (primaryRes && !primaryRes.is_error && primaryRes.answer) {
        chatHistory.push({ role: "user", content: query });
        chatHistory.push({ role: "assistant", content: primaryRes.answer });
      }
      savedTranscript.push({ type: "assistant", results: activeResults });
      saveChatState();
      updateHistoryCounter();
      updateStatusLast();
    } else {
      loadingEl.remove();
    }

    refreshHealth();
    messages.scrollTop = messages.scrollHeight;
  }
}

function clearChat() {
  chatHistory = [];
  savedTranscript = [];
  try {
    localStorage.removeItem(STORAGE_KEY);
  } catch (_) {}

  // Kembalikan slider ke nilai awal
  const defaults = { sbC: 0.7, sbU: 0.5, sbR: 0.8 };
  Object.entries(defaults).forEach(([id, v]) => {
    $(id).value = v;
  });
  $("sbCVal").textContent = defaults.sbC.toFixed(2);
  $("sbUVal").textContent = defaults.sbU.toFixed(2);
  $("sbRVal").textContent = defaults.sbR.toFixed(2);

  renderTranscriptToDom();
  setSandboxEmpty(true);
}

/* ================= Init ================= */

document.addEventListener("DOMContentLoaded", () => {
  welcomeNode = document.querySelector("#messages .welcome-bubble");

  // Tandai field pengaturan yang diubah user (slider τ di panel sandbox hanya simulasi).
  const watchedFields = {
    baseUrlInput: "base_url",
    modelInput: "model",
    mockToggle: "mock_mode",
    thetaInput: "theta",
    bmaxInput: "b_max",
    escToggle: "enable_escalation",
  };
  Object.entries(watchedFields).forEach(([id, key]) => {
    const el = $(id);
    if (!el) return;
    ["input", "change"].forEach((ev) => el.addEventListener(ev, () => dirtyCfg.add(key)));
  });

  const tauSlider = $("tauSlider");
  tauSlider.step = "0.005";
  tauSlider.addEventListener("input", (e) => {
    $("tauVal").textContent = fmtTau(e.target.value);
    updateSandbox();
  });
  ["sbC", "sbU", "sbR"].forEach((id) => {
    $(id).addEventListener("input", updateSandbox);
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  $("detailFisBtn").addEventListener("click", () => {
    document.querySelector('.tab-btn[data-tab="hasil"]').click();
  });

  const settingsModal = $("settingsModal");
  document.querySelectorAll(".nav-item").forEach((item) => {
    item.addEventListener("click", () => {
      const target = item.dataset.nav;
      if (target === "pengaturan") {
        settingsModal.classList.add("open");
        return;
      }
      document.querySelectorAll(".nav-item").forEach((n) => n.classList.remove("active"));
      item.classList.add("active");
      $("sidebar").classList.remove("open");

      if (target === "sandbox") {
        $("sandboxPanel").scrollIntoView({ behavior: "smooth" });
      } else if (target === "riwayat") {
        $("messages").scrollIntoView({ behavior: "smooth" });
      } else {
        window.scrollTo({ top: 0, behavior: "smooth" });
      }
    });
  });

  $("closeSettingsBtn").addEventListener("click", () => settingsModal.classList.remove("open"));
  settingsModal.addEventListener("click", (e) => {
    if (e.target === settingsModal) settingsModal.classList.remove("open");
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") settingsModal.classList.remove("open");
  });

  const themeToggle = $("themeToggle");
  const applyTheme = (isDark) => {
    document.documentElement.setAttribute("data-theme", isDark ? "dark" : "light");
    themeToggle.checked = isDark;
    try {
      localStorage.setItem(THEME_KEY, isDark ? "dark" : "light");
    } catch (_) {}
  };
  themeToggle.addEventListener("change", (e) => applyTheme(e.target.checked));
  $("quickThemeBtn").addEventListener("click", () => {
    const currentlyDark = document.documentElement.getAttribute("data-theme") !== "light";
    applyTheme(!currentlyDark);
  });
  let storedTheme = null;
  try {
    storedTheme = localStorage.getItem(THEME_KEY);
  } catch (_) {}
  applyTheme(storedTheme ? storedTheme === "dark" : true);

  const langSelect = $("langSelect");
  langSelect.addEventListener("change", (e) => applyLanguage(e.target.value));
  let initialLang = "ID";
  try {
    const storedLang = localStorage.getItem(LANG_KEY);
    if (storedLang === "ID" || storedLang === "EN") initialLang = storedLang;
  } catch (_) {}
  langSelect.value = initialLang;
  currentLang = initialLang;

  $("mobileMenuBtn").addEventListener("click", () => $("sidebar").classList.toggle("open"));

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => sendQuery(chip.dataset.q));
  });
  $("quickMathBtn").addEventListener("click", () => {
    const el = $("promptInput");
    el.value = "Find the number of positive integers n <= 1000 such that n^2 + 1 is divisible by 5 and n is not divisible by 3.";
    autosizePrompt();
    el.focus();
  });

  $("saveCfgBtn").addEventListener("click", saveConfig);
  $("refreshHealthBtn").addEventListener("click", refreshHealth);
  $("sendBtn").addEventListener("click", () => sendQuery());
  $("clearBtn").addEventListener("click", clearChat);

  const promptEl = $("promptInput");
  promptEl.addEventListener("input", autosizePrompt);
  promptEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      sendQuery();
    }
  });

  restoreChatState();
  applyLanguage(initialLang);
  loadConfig();
});