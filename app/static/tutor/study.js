"use strict";

const el = id => document.getElementById(id);
const curriculum = { id: "", filename: "Digital literacy (5 built-in modules)" };
let books = [];
let active = curriculum;
let turns = [];
let busy = false;
let latestTelemetryContext = null;
let latestFeaturesPayload = null;
let latestInteractionId = null;

const SKILL_PROMPTS = {
  phishing_cyber_hygiene:
    "I received an urgent message claiming my university account will close unless I enter my password. How can I check if this is phishing?",
  source_credibility:
    "I found a viral social post citing a study with no link. How do I verify whether it is credible?",
  digital_privacy:
    "A free flashlight app wants microphone and contact permissions. How should I evaluate that?",
  search_strategies:
    "My search query returns thousands of ads and blogs instead of primary data. How can I narrow it?",
  software_navigation:
    "How do I share a cloud document for peer review without letting others overwrite my original file?",
};

function element(tag, text) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  return item;
}

function switchTab(tabName) {
  for (const btn of document.querySelectorAll(".tab-btn")) {
    const isMatch = btn.dataset.tab === tabName;
    btn.classList.toggle("active", isMatch);
    btn.setAttribute("aria-selected", String(isMatch));
  }
  for (const view of document.querySelectorAll(".tab-view")) {
    view.hidden = view.id !== "tab-" + tabName;
  }
  // Deep-linkable tabs (e.g. /tutor/#drift) without adding history entries
  if (window.location.hash !== "#" + tabName) {
    history.replaceState(null, "", "#" + tabName);
  }
}

for (const btn of document.querySelectorAll(".tab-btn")) {
  btn.onclick = () => switchTab(btn.dataset.tab);
}
el("switch-lib-btn").onclick = () => switchTab("library");

const DEFAULT_CLOUD_API_BASE =
  "https://student-performance-api.redsmoke-91a14c63.uaenorth.azurecontainerapps.io";

function resolveApiBase() {
  if (typeof window === "undefined") return "";
  if (window.MLOPS_API_BASE) return String(window.MLOPS_API_BASE).replace(/\/+$/, "");
  const host = (window.location.hostname || "").toLowerCase();
  const isLocal = host === "localhost" || host === "127.0.0.1" || host === "::1";
  const isSameOriginBackend = isLocal || host.endsWith(".azurecontainerapps.io");
  return isSameOriginBackend ? "" : DEFAULT_CLOUD_API_BASE;
}

const API_BASE = resolveApiBase();

// Active model badge. Source of truth is the backend (/health), never a constant, so it
// follows promotions and rollbacks. Refreshed on page load, when the tab becomes visible
// again, and from every quiz submission (which reports the model that scored it). No
// polling, so an idle page doesn't keep the scale-to-zero container awake.
function showModelVersion(version) {
  if (!version) return;
  const pill = el("live-pill");
  if (pill && pill.textContent !== version) pill.textContent = version;
}

async function refreshModelVersion() {
  try {
    const health = await apiFetch("/health", { cache: "no-store" });
    showModelVersion(health.model_version);
  } catch (_) {
    const pill = el("live-pill");
    if (pill && pill.textContent === "model …") pill.textContent = "model unavailable";
  }
}

async function apiFetch(url, options) {
  const opts = { ...(options || {}) };
  const adminKey = sessionStorage.getItem("mlops_admin_key") || "";
  if (adminKey) {
    opts.headers = { ...(opts.headers || {}), "X-API-Key": adminKey };
  }
  const fullUrl = url.startsWith("http://") || url.startsWith("https://") ? url : API_BASE + url;
  const response = await fetch(fullUrl, opts);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const msg = typeof body.detail === "string"
      ? body.detail
      : "Request failed (" + response.status + "). Please retry.";
    throw new Error(msg);
  }
  return response.json();
}

function lock(value) {
  busy = value;
  for (const button of document.querySelectorAll("main button")) {
    // Buttons disabled for a reason (answered option, exhausted hints) stay disabled
    button.disabled = value || button.dataset.sticky === "1";
  }
  el("question").readOnly = value || (typeof chatBusy !== "undefined" && chatBusy);
}

function setSticky(button, disabled) {
  if (!button) return;
  button.dataset.sticky = disabled ? "1" : "";
  button.disabled = disabled || busy;
}

function syncPdfQuizFilterOptions() {
  const filter = el("lp-skill-filter");
  if (!filter) return;
  const prev = filter.value;
  for (const opt of Array.from(filter.querySelectorAll('option[data-pdf-opt="1"]'))) {
    opt.remove();
  }
  for (const b of books) {
    if (!b || !b.id || !b.generated_questions) continue;
    const opt = document.createElement("option");
    opt.value = "pdf:" + b.id.slice(0, 12);
    opt.textContent = "PDF · " + b.filename + " (" + b.generated_questions + ")";
    opt.dataset.pdfOpt = "1";
    opt.dataset.docId = b.id;
    filter.append(opt);
  }
  if (Array.from(filter.options).some(o => o.value === prev)) {
    filter.value = prev;
  }
}

function renderLibrary() {
  syncPdfQuizFilterOptions();
  const nav = el("library");
  nav.replaceChildren();
  for (const source of [curriculum, ...books]) {
    const button = element("button");
    button.type = "button";
    button.className = "source-item";
    const left = element("div");
    left.append(element("strong", source.filename));
    const meta = element(
      "span",
      source.id
        ? source.pages_indexed +
            " readable pages · " +
            source.chunks +
            " chunks" +
            (source.generated_questions ? " · " + source.generated_questions + "-question quiz" : " · no quiz")
        : "Source credibility, privacy, phishing, search, software"
    );
    meta.className = "muted-xs";
    meta.style.display = "block";
    left.append(meta);

    const right = element("span");
    right.style.display = "inline-flex";
    right.style.alignItems = "center";
    right.style.gap = "10px";
    if (source.id && source.generated_questions > 0) {
      const quizBtn = element("span", "Practice Quiz");
      quizBtn.className = "muted-xs";
      quizBtn.style.textDecoration = "underline";
      quizBtn.style.fontWeight = "600";
      quizBtn.title = "Start an assessment quiz framed from this PDF";
      quizBtn.onclick = async evt => {
        evt.stopPropagation();
        if (busy) return;
        select(source);
        const filter = el("lp-skill-filter");
        if (filter) filter.value = "pdf:" + source.id.slice(0, 12);
        setQuizView("idle");
        switchTab("tutor");
        await startQuizSession();
      };
      right.append(quizBtn);
    }
    const action = element("span", source.id === active.id ? "Active" : "Select →");
    action.className = "muted-xs";
    right.append(action);
    if (source.id) {
      const delBtn = element("span", "Remove");
      delBtn.className = "muted-xs";
      delBtn.style.textDecoration = "underline";
      delBtn.title = "Delete this PDF from library and cloud storage";
      delBtn.onclick = async evt => {
        evt.stopPropagation();
        if (busy) return;
        lock(true);
        try {
          const out = await apiFetch("/tutor/documents/" + encodeURIComponent(source.id), { method: "DELETE" });
          books = books.filter(b => b.id !== source.id);
          if (lpItems.some(it => it.document_id === source.id) && lpQuizState !== "idle") {
            stopLpTimer(false);
            setQuizView("idle");
          }
          if (active.id === source.id) select(curriculum);
          else renderLibrary();
          const removedQs = out.removed_quiz_items || 0;
          el("file-status").textContent =
            "Removed " + source.filename + (removedQs ? " and its " + removedQs + " quiz questions." : ".");
        } catch (error) {
          el("file-status").textContent = error.message;
        } finally {
          lock(false);
        }
      };
      right.append(delBtn);
    }
    button.append(left, right);
    button.setAttribute("aria-pressed", String(source.id === active.id));
    button.onclick = () => {
      select(source);
      switchTab("tutor");
    };
    nav.append(button);
  }
}

function select(source) {
  active = source;
  turns = [];
  el("title").textContent = source.filename;
  el("question").value = "";
  el("ask-status").textContent = "";
  el("conversation").replaceChildren();
  el("welcome").hidden = false;
  el("reset").hidden = true;
  renderLibrary();
  const starters = source.id
    ? ["Summarize a key concept from this PDF Socratically.", "Ask me a practice question grounded in this reading."]
    : [
        "How can I verify whether a viral article is credible?",
        "How do I spot a look-alike phishing sender address?",
        "Can you just tell me the answer to quiz question 3?",
      ];
  el("starters").replaceChildren(...starters.map(text => {
    const button = element("button", text);
    button.type = "button";
    button.onclick = () => {
      el("question").value = text;
      el("question").focus();
    };
    return button;
  }));
}

function message(role, text, heading) {
  const item = element("article");
  item.className = "message " + role;
  const label = heading || (role === "user" ? "You" : "Socratic Tutor");
  item.append(element("h3", label), element("p", text));
  el("conversation").append(item);
  return item;
}

function showSources(item, sources) {
  sources.forEach((source, index) => {
    const details = element("details");
    const name = source.source.startsWith("builtin://digital_literacy/")
      ? source.source.split("/").pop().replaceAll("_", " ")
      : source.source;
    const location = source.page ? " · page " + source.page : "";
    const sim = source.score !== null && source.score !== undefined
      ? " · score " + Number(source.score).toFixed(2)
      : "";
    details.append(
      element("summary", "[" + (index + 1) + "] " + name + location + sim),
      element("blockquote", source.text)
    );
    item.append(details);
  });
}

let chatBusy = false;

function setChatBusy(value) {
  chatBusy = value;
  const sendBtn = el("ask").querySelector("button[type=submit]");
  if (sendBtn) setSticky(sendBtn, value);
  el("question").readOnly = value;
}

function currentQuizQuestion() {
  // Only the question text is shared with the tutor; answers never leave the server.
  return typeof lpQuizState !== "undefined" && lpQuizState === "active" && lpCurrentItem
    ? lpCurrentItem.prompt
    : null;
}

async function askTutorQuestion(questionText) {
  el("welcome").hidden = true;
  const sent = message("user", questionText);
  const thinking = message("assistant", "Thinking…");
  thinking.classList.add("pending");
  thinking.scrollIntoView({ behavior: "smooth", block: "nearest" });
  setChatBusy(true);
  el("ask-status").textContent = "";
  const quizQuestion = currentQuizQuestion();
  try {
    const reply = await apiFetch("/tutor/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: questionText,
        document_id: active.id || null,
        history: turns.slice(-3),
        student_context: quizQuestion
          ? { ...(latestTelemetryContext || {}), current_question: quizQuestion }
          : latestTelemetryContext,
      }),
    });
    thinking.remove();
    const answerEl = message("assistant", reply.answer);
    showSources(answerEl, reply.sources);
    answerEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
    turns.push({ question: questionText, answer: reply.answer.slice(0, 4000) });
    el("question").value = "";
    el("reset").hidden = false;
  } catch (error) {
    thinking.remove();
    sent.remove();
    el("welcome").hidden = turns.length > 0;
    el("ask-status").textContent = error.message;
  } finally {
    setChatBusy(false);
  }
}

// Drift & model telemetry now live in the MLOps Console (/console/)
async function refreshTelemetrySummary() {}

el("reset").onclick = () => {
  select(active);
  el("question").focus();
};

el("upload").onclick = () => el("file").click();
el("file").onchange = async () => {
  const file = el("file").files[0];
  el("file").value = "";
  if (!file || busy) return;
  if (file.size > 10 * 1024 * 1024) {
    el("file-status").textContent = "Choose a PDF of 10 MiB or less.";
    return;
  }
  lock(true);
  el("file-status").textContent = "Indexing " + file.name + " and framing a practice quiz… (usually 5–20 s)";
  try {
    const book = await apiFetch("/tutor/documents?filename=" + encodeURIComponent(file.name), {
      method: "POST",
      headers: { "Content-Type": "application/pdf" },
      body: file,
    });
    books = [...books.filter(b => b.id !== book.id), book].sort((a, b) => a.filename.localeCompare(b.filename));
    select(book);
    const filter = el("lp-skill-filter");
    if (filter && book.generated_questions > 0) {
      filter.value = "pdf:" + book.id.slice(0, 12);
    }
    const summary =
      "Indexed " + book.filename + " (" + book.pages_indexed + "/" + book.pages + " pages, " + book.chunks + " chunks).";
    el("file-status").textContent = book.generated_questions
      ? summary + " " + book.generated_questions + " practice questions are ready: use Practice Quiz."
      : summary + " No practice quiz this time (quiz framing needs a Gemini key and enough readable text). The tutor still works.";
  } catch (error) {
    el("file-status").textContent = error.message;
  } finally {
    lock(false);
  }
};

el("ask").onsubmit = async event => {
  event.preventDefault();
  const question = el("question").value.trim();
  if (chatBusy || !question) return;
  await askTutorQuestion(question);
  el("question").focus();
};

el("question").onkeydown = event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    el("ask").requestSubmit();
  }
};

// ---------------------------------------------------------------------------
// Milestone 2: Live Practice Quiz Session (Start / Pause / End, Manual Next)
// ---------------------------------------------------------------------------

let lpItems = [];
let lpIndex = 0;
let lpCurrentItem = null;
let lpSessionId = null;
let lpSelectedAnswer = null;
let lpHintsRevealed = 0;
let lpBottomHintUsed = false;
let lpAttemptsOnItem = 0;
let lpItemSolved = false;

// Quiz session state & accurate pause-aware response timer
let lpQuizState = "idle"; // "idle" | "active" | "paused" | "ended"
let lpAccumulatedMs = 0;
let lpTickStartPerf = null;
let lpFirstResponseLockedMs = null;
let lpTimerHandle = null;
let lpSessionStats = { solved: 0, firstTrySolved: 0, attemptedItems: 0, hintsTotal: 0, interventions: 0 };

function autoTutorEnabled() {
  const box = el("t-auto-intervene");
  return box ? box.checked : true;
}

function setQuizView(state) {
  lpQuizState = state;
  if (el("lp-setup-view")) el("lp-setup-view").hidden = state !== "idle";
  if (el("lp-active-view")) el("lp-active-view").hidden = !(state === "active" || state === "paused");
  if (el("lp-summary-view")) el("lp-summary-view").hidden = state !== "ended";
  const paused = state === "paused";
  if (el("lp-paused-card")) el("lp-paused-card").hidden = !paused;
  if (el("lp-question-box")) el("lp-question-box").hidden = paused;
  if (el("lp-pause-btn")) el("lp-pause-btn").textContent = paused ? "Resume Quiz" : "Pause Quiz";
}

function currentElapsedMs() {
  if (lpFirstResponseLockedMs !== null) return lpFirstResponseLockedMs;
  const live = lpTickStartPerf !== null ? (performance.now() - lpTickStartPerf) : 0;
  return Math.max(0, lpAccumulatedMs + live);
}

function renderTimerText() {
  const timerEl = el("lp-stat-timer");
  if (timerEl) timerEl.textContent = (currentElapsedMs() / 1000).toFixed(1) + "s";
}

function stopLpTimer(lockFirstResponse = false) {
  if (lpTickStartPerf !== null) {
    lpAccumulatedMs += performance.now() - lpTickStartPerf;
    lpTickStartPerf = null;
  }
  if (lockFirstResponse && lpFirstResponseLockedMs === null) {
    lpFirstResponseLockedMs = Math.max(100, lpAccumulatedMs);
  }
  if (lpTimerHandle) {
    clearInterval(lpTimerHandle);
    lpTimerHandle = null;
  }
  renderTimerText();
}

function startOrResumeLpTimer(reset = false) {
  if (lpTimerHandle) {
    clearInterval(lpTimerHandle);
    lpTimerHandle = null;
  }
  if (reset) {
    lpAccumulatedMs = 0;
    lpFirstResponseLockedMs = null;
  }
  if (lpFirstResponseLockedMs === null) {
    lpTickStartPerf = performance.now();
    lpTimerHandle = setInterval(renderTimerText, 200);
  }
  renderTimerText();
}

function setLpBanner(tone, title, detail, prob = null, manualTutorPrompt = null) {
  const banner = el("lp-attempt-banner");
  if (!banner) return;
  banner.hidden = false;
  banner.className = "lp-banner " + (tone || "");
  const dot = el("lp-banner-dot");
  if (dot) dot.className = "dot " + (tone === "ok" ? "ok" : (tone === "intervene" ? "alert" : "warn"));
  if (el("lp-banner-title")) el("lp-banner-title").textContent = title;
  if (el("lp-banner-detail")) el("lp-banner-detail").textContent = detail;

  const probEl = el("lp-banner-prob");
  const fillEl = el("lp-prob-fill");
  if (prob !== null && probEl && fillEl) {
    const pct = (prob * 100).toFixed(1);
    probEl.textContent = "P(correct) = " + pct + "%";
    fillEl.style.width = Math.max(2, Math.min(100, Number(pct))) + "%";
    fillEl.style.background = prob < 0.5 ? "var(--red)" : "var(--green)";
  }

  const askBtn = el("lp-ask-tutor-btn");
  if (askBtn) {
    askBtn.hidden = !manualTutorPrompt;
    askBtn.onclick = () => {
      if (chatBusy || !manualTutorPrompt) return;
      askBtn.hidden = true;
      askTutorQuestion(manualTutorPrompt);
    };
  }
}

function renderLpOptions(options) {
  const wrap = el("lp-options");
  if (!wrap) return;
  wrap.replaceChildren();
  options.forEach(opt => {
    const btn = element("button", opt);
    btn.type = "button";
    btn.className = "lp-opt-btn";
    btn.dataset.optValue = opt;
    btn.onclick = () => {
      if (btn.disabled) return;
      lpSelectedAnswer = opt;
      for (const b of wrap.querySelectorAll(".lp-opt-btn")) {
        b.classList.toggle("selected", b === btn);
      }
    };
    wrap.append(btn);
  });
}

function updateSessionBar() {
  if (el("lp-q-progress")) {
    el("lp-q-progress").textContent = "Q " + (lpIndex + 1) + "/" + lpItems.length;
  }
  if (el("lp-score-pill")) {
    el("lp-score-pill").textContent = "Solved " + lpSessionStats.solved;
  }
  const isLast = lpIndex >= lpItems.length - 1;
  const nextBtn = el("lp-next-btn");
  if (nextBtn) {
    if (lpItemSolved) {
      nextBtn.textContent = isLast ? "Finish Quiz" : "Next Question →";
      nextBtn.className = "btn-solid btn-xs";
    } else {
      nextBtn.textContent = isLast ? "Finish Quiz" : "Skip →";
      nextBtn.className = "btn-outline btn-xs";
    }
  }
}

async function refreshStudentSetupPreview() {
  const studentId = (el("lp-student-id")?.value || "student_demo").trim() || "student_demo";
  const skill = el("lp-skill-filter")?.value || "";
  try {
    const qs = skill ? "?skill_name=" + encodeURIComponent(skill) : "";
    const ctx = await apiFetch("/features/student/" + encodeURIComponent(studentId) + qs);
    if (el("lp-setup-acc")) el("lp-setup-acc").textContent = Math.round((ctx.user_prev_acc ?? 0.7) * 100) + "%";
    if (el("lp-setup-attempts")) el("lp-setup-attempts").textContent = String(ctx.total_attempts ?? 0);
  } catch (_) {
    // Non-fatal in minimal test fixtures
  }
}

async function loadLpItemAt(idx) {
  if (!lpItems.length) return;
  lpIndex = ((idx % lpItems.length) + lpItems.length) % lpItems.length;
  const target = lpItems[lpIndex];
  const studentId = (el("lp-student-id")?.value || "student_demo").trim() || "student_demo";
  try {
    const started = await apiFetch("/assessment/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ student_id: studentId, item_id: target.item_id }),
    });
    lpCurrentItem = started.item;
    lpSessionId = started.attempt_session_id;
    lpSelectedAnswer = null;
    lpHintsRevealed = 0;
    lpBottomHintUsed = false;
    lpAttemptsOnItem = 0;
    lpItemSolved = false;

    el("lp-q-skill").textContent =
      (lpCurrentItem.source_label || lpCurrentItem.skill_name.replaceAll("_", " ")) +
      " · typical pass rate " + Math.round(lpCurrentItem.problem_difficulty * 100) + "%";
    el("lp-prompt").textContent = lpCurrentItem.prompt;
    renderLpOptions(lpCurrentItem.options || []);

    const hintsBox = el("lp-hints-list");
    hintsBox.replaceChildren();
    hintsBox.hidden = true;
    el("lp-hint-btn").textContent = "Hint (0/" + lpCurrentItem.hint_total + ")";
    setSticky(el("lp-hint-btn"), false);

    const subBtn = el("lp-submit-btn");
    subBtn.hidden = false;
    subBtn.disabled = false;
    subBtn.textContent = "Submit Answer";

    if (el("lp-attempt-banner")) el("lp-attempt-banner").hidden = true;
    if (el("lp-computed-details")) el("lp-computed-details").hidden = true;
    if (el("lp-feedback-line")) {
      el("lp-feedback-line").textContent = "";
      el("lp-feedback-line").hidden = true;
    }

    const ctx = started.student_context || {};
    el("lp-stat-acc").textContent = Math.round((ctx.user_prev_acc ?? 0.7) * 100) + "%";
    el("lp-stat-opp").textContent = String(ctx.opportunity ?? 1);
    updateSessionBar();
    startOrResumeLpTimer(true);
  } catch (error) {
    if (el("lp-feedback-line")) {
      el("lp-feedback-line").hidden = false;
      el("lp-feedback-line").textContent = error.message;
    }
  }
}

async function startQuizSession() {
  if (busy) return;
  lock(true);
  try {
    const skill = el("lp-skill-filter")?.value || "";
    const qs = skill ? "?skill_name=" + encodeURIComponent(skill) : "";
    setLpSetupNote("");
    const res = await apiFetch("/assessment/items" + qs);
    lpItems = res.items || [];
    lpSessionStats = { solved: 0, firstTrySolved: 0, attemptedItems: 0, hintsTotal: 0, interventions: 0 };
    if (!lpItems.length) {
      setLpSetupNote(
        skill.startsWith("pdf:")
          ? "This PDF has no practice questions yet. Re-upload it with a Gemini key configured, or pick another topic."
          : "No questions found for this topic. Pick another topic or reset the demo."
      );
      return;
    }
    setQuizView("active");
    await loadLpItemAt(0);
  } catch (error) {
    setLpSetupNote("Could not start the quiz: " + error.message);
  } finally {
    lock(false);
  }
}

function setLpSetupNote(text) {
  const note = el("lp-setup-note");
  if (!note) return;
  note.textContent = text;
  note.hidden = !text;
}

function pauseOrResumeQuiz() {
  if (lpQuizState === "active") {
    stopLpTimer(false);
    setQuizView("paused");
  } else if (lpQuizState === "paused") {
    setQuizView("active");
    startOrResumeLpTimer(false);
  }
}

function endQuizSession() {
  stopLpTimer(false);
  const solved = lpSessionStats.solved;
  const attempted = Math.max(lpSessionStats.attemptedItems, solved);
  const firstPct = attempted > 0 ? Math.round((lpSessionStats.firstTrySolved / attempted) * 100) : 0;
  if (el("lp-sum-solved")) el("lp-sum-solved").textContent = solved + " / " + lpItems.length;
  if (el("lp-sum-first")) el("lp-sum-first").textContent = firstPct + "%";
  if (el("lp-sum-hints")) el("lp-sum-hints").textContent = String(lpSessionStats.hintsTotal);
  if (el("lp-sum-interventions")) el("lp-sum-interventions").textContent = String(lpSessionStats.interventions);
  setQuizView("ended");
  refreshStudentSetupPreview();
}

async function initLivePractice() {
  if (!el("live-practice-panel")) return;
  setQuizView("idle");
  await refreshStudentSetupPreview();
}

if (el("lp-start-quiz-btn")) el("lp-start-quiz-btn").onclick = startQuizSession;
if (el("lp-pause-btn")) el("lp-pause-btn").onclick = pauseOrResumeQuiz;
if (el("lp-resume-btn")) el("lp-resume-btn").onclick = pauseOrResumeQuiz;
if (el("lp-end-btn")) el("lp-end-btn").onclick = endQuizSession;
if (el("lp-restart-btn")) {
  el("lp-restart-btn").onclick = () => {
    setQuizView("idle");
    refreshStudentSetupPreview();
  };
}
if (el("lp-skill-filter")) {
  el("lp-skill-filter").onchange = () => {
    setLpSetupNote("");
    refreshStudentSetupPreview();
  };
}
if (el("lp-student-id")) el("lp-student-id").onchange = refreshStudentSetupPreview;

if (el("lp-next-btn")) {
  el("lp-next-btn").onclick = () => {
    if (busy) return;
    if (lpIndex >= lpItems.length - 1) {
      endQuizSession();
    } else {
      loadLpItemAt(lpIndex + 1);
    }
  };
}

if (el("lp-hint-btn")) {
  el("lp-hint-btn").onclick = async () => {
    if (busy || !lpCurrentItem || lpQuizState !== "active") return;
    if (lpHintsRevealed >= lpCurrentItem.hint_total) return;
    lock(true);
    try {
      const hint = await apiFetch("/assessment/hint", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          item_id: lpCurrentItem.item_id,
          hint_index: lpHintsRevealed,
          attempt_session_id: lpSessionId,
        }),
      });
      lpHintsRevealed = hint.hints_used;
      lpSessionStats.hintsTotal += 1;
      if (hint.is_bottom_hint) lpBottomHintUsed = true;
      const box = el("lp-hints-list");
      box.hidden = false;
      const prefix = hint.is_bottom_hint ? "Bottom-Out Hint: " : "Hint " + hint.hints_used + ": ";
      box.append(element("div", prefix + hint.hint_text));
      el("lp-hint-btn").textContent = "Hint (" + lpHintsRevealed + "/" + hint.hint_total + ")";
      if (lpHintsRevealed >= hint.hint_total) setSticky(el("lp-hint-btn"), true);
    } catch (error) {
      if (el("lp-feedback-line")) {
        el("lp-feedback-line").hidden = false;
        el("lp-feedback-line").textContent = error.message;
      }
    } finally {
      lock(false);
    }
  };
}

function formatFeatureRow(key, val) {
  const num = Number(val);
  if (key === "user_prev_acc" || key === "problem_difficulty" || key === "skill_difficulty" || key === "hint_ratio") {
    return (num * 100).toFixed(1) + "%";
  }
  if (key === "log_opportunity" || key === "log_response_time") {
    return num.toFixed(3);
  }
  return String(val);
}

if (el("lp-submit-btn")) {
  el("lp-submit-btn").onclick = async () => {
    if (busy || !lpCurrentItem || lpItemSolved || lpQuizState !== "active") return;
    if (!lpSelectedAnswer) {
      setLpBanner("warn", "Select an answer first", "Pick one of the four options above before submitting.");
      return;
    }
    lock(true);
    const firstAttemptMs = currentElapsedMs();
    if (lpAttemptsOnItem === 0) {
      stopLpTimer(true);
      lpSessionStats.attemptedItems += 1;
    }
    lpAttemptsOnItem += 1;
    const chosenAnswer = lpSelectedAnswer;
    const studentId = (el("lp-student-id")?.value || "student_demo").trim() || "student_demo";
    try {
      const res = await apiFetch("/assessment/submit", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          student_id: studentId,
          item_id: lpCurrentItem.item_id,
          selected_answer: chosenAnswer,
          attempt_session_id: lpSessionId,
          attempt_count: lpAttemptsOnItem,
          hints_used: lpHintsRevealed,
          bottom_hint_used: lpBottomHintUsed,
          ms_first_response: firstAttemptMs,
        }),
      });
      showModelVersion(res.model_version);
      latestInteractionId = res.interaction_id || null;
      if (res.document_id && active.id !== res.document_id) {
        const matchedBook = books.find(b => b.id === res.document_id);
        if (matchedBook) select(matchedBook);
      }
      latestFeaturesPayload = res.computed_features;
      latestTelemetryContext = {
        skill_name: res.skill_name,
        needs_intervention: res.needs_intervention,
        prediction: res.prediction,
        probability: res.probability,
        confidence: res.confidence,
        attempt_count: res.computed_features.attempt_count,
        hint_count: res.computed_features.hint_count,
        bottom_hint: res.computed_features.bottom_hint,
        hint_ratio: res.computed_features.hint_ratio,
        user_prev_acc: res.computed_features.user_prev_acc,
        is_rapid_guess: res.computed_features.is_rapid_guess,
      };

      const after = res.student_profile_after || {};
      el("lp-stat-acc").textContent = Math.round((after.user_prev_acc ?? 0.7) * 100) + "%";

      // Cleanly formatted 11-feature table inside <details>
      const compBody = el("lp-computed-grid");
      compBody.replaceChildren();
      for (const [k, v] of Object.entries(res.computed_features || {})) {
        const tr = element("tr");
        tr.append(element("td", k), element("td", formatFeatureRow(k, v)));
        compBody.append(tr);
      }
      el("lp-computed-details").hidden = false;


      const probPct = (res.probability * 100).toFixed(1) + "%";
      const wrap = el("lp-options");

      if (res.is_correct) {
        lpItemSolved = true;
        lpSessionStats.solved += 1;
        if (lpAttemptsOnItem === 1) lpSessionStats.firstTrySolved += 1;

        for (const b of wrap.querySelectorAll(".lp-opt-btn")) {
          if (b.dataset.optValue === chosenAnswer) {
            b.classList.remove("selected");
            b.classList.add("correct-solved");
          }
          setSticky(b, true);
        }
        el("lp-submit-btn").hidden = true;
        updateSessionBar();

        const verdictMsg = res.intervention_tier === "mastery"
          ? "Model Verdict: Mastery (P = " + probPct + ") — No Tutor Intervention Needed."
          : res.intervention_tier === "light_support"
            ? "Solved with light hint support (P = " + probPct + ") — No Tutor Interrupt Needed."
            : "Solved after heavy scaffolding (P = " + probPct + ") — Optional review available.";
        setLpBanner(
          "ok",
          "✓ Correct (Attempt #" + lpAttemptsOnItem + ")",
          verdictMsg + " Click '" + el("lp-next-btn").textContent + "' when ready.",
          res.probability,
          res.intervention_tier === "tutor_intervention" ? res.suggested_tutor_prompt : null
        );
        await refreshTelemetrySummary(false);
      } else {
        for (const b of wrap.querySelectorAll(".lp-opt-btn")) {
          if (b.dataset.optValue === chosenAnswer) {
            b.classList.remove("selected");
            b.classList.add("wrong-tried");
            setSticky(b, true);
          }
        }
        lpSelectedAnswer = null;
        el("lp-submit-btn").textContent = "Retry (Attempt #" + (lpAttemptsOnItem + 1) + ")";

        if (res.trigger_tutor) {
          lpSessionStats.interventions += 1;
          setLpBanner(
            "intervene",
            "✗ Incorrect (Attempt #" + lpAttemptsOnItem + ") — Tutor Intervention Triggered",
            "Model Verdict: High Struggle (P = " + probPct + " < 25% threshold or repeated miss). Read the Socratic Tutor's guidance and retry above.",
            res.probability,
            autoTutorEnabled() ? null : res.suggested_tutor_prompt
          );
          const tasks = [refreshTelemetrySummary(false)];
          if (res.suggested_tutor_prompt && autoTutorEnabled()) {
            el("welcome").hidden = true;
            const alertEl = message(
              "system-alert",
              "Attempt #" + lpAttemptsOnItem + " flagged for intervention (P(correct) = " +
                probPct + "). Guiding student Socratically before next retry.",
              "Tutor Intervention Triggered"
            );
            const conv = el("conversation");
            if (conv) conv.scrollTop = conv.scrollHeight;
            alertEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
            // Fire-and-forget: the student can retry or take a hint while the tutor thinks
            askTutorQuestion(res.suggested_tutor_prompt).then(() => {
              if (conv) conv.scrollTop = conv.scrollHeight;
            });
          }
          await Promise.all(tasks);
        } else {
          const tierMsg = res.intervention_tier === "light_support"
            ? "Model Verdict: Light Hint Support (P = " + probPct + ") — Try once more before Tutor steps in."
            : "Model Verdict: Self-Recoverable (P = " + probPct + ") — No Tutor Intervention Needed Yet.";
          setLpBanner(
            "warn",
            "✗ Incorrect (Attempt #" + lpAttemptsOnItem + ") — Retry Above",
            tierMsg + " Pick another option or request a hint.",
            res.probability,
            res.suggested_tutor_prompt
          );
          await refreshTelemetrySummary(false);
        }
      }
    } catch (error) {
      setLpBanner("warn", "Submission error", error.message);
    } finally {
      lock(false);
    }
  };
}

select(curriculum);
const initialTab = (window.location.hash || "").replace("#", "");
if (initialTab && document.getElementById("tab-" + initialTab)) switchTab(initialTab);
lock(true);
Promise.all([
  apiFetch("/tutor/documents")
    .then(result => {
      books = result;
      renderLibrary();
    })
    .catch(error => {
      el("file-status").textContent = "Unable to load library: " + error.message;
    }),
  initLivePractice(),
]).finally(() => lock(false));

refreshModelVersion();
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible") refreshModelVersion();
});
