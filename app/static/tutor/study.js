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
let featureDescriptions = {};
let lastDriftState = { isDrifted: false, isModelDrift: false };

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

const PRESETS = {
  mastery: { attempts: 1, hints: 0, rtSec: 12, prevAcc: 0.88, probDiff: 0.80, skillDiff: 0.75, opp: 12, bottomHint: false },
  struggling: { attempts: 5, hints: 3, rtSec: 40, prevAcc: 0.25, probDiff: 0.28, skillDiff: 0.38, opp: 1, bottomHint: true },
  rapid: { attempts: 4, hints: 2, rtSec: 1.5, prevAcc: 0.42, probDiff: 0.45, skillDiff: 0.50, opp: 2, bottomHint: true },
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
  if (typeof onTabShown === "function") onTabShown(tabName);
  // Deep-linkable tabs (e.g. /tutor/#drift) without adding history entries
  if (window.location.hash !== "#" + tabName) {
    history.replaceState(null, "", "#" + tabName);
  }
}

for (const btn of document.querySelectorAll(".tab-btn")) {
  btn.onclick = () => switchTab(btn.dataset.tab);
}
el("open-xai-btn").onclick = () => switchTab("explain");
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

if (typeof window !== "undefined" && window.location.hostname) {
  const proto = window.location.protocol || "http:";
  const host = window.location.hostname.toLowerCase();
  const isLocal = host === "localhost" || host === "127.0.0.1" || host === "::1";
  if (isLocal) {
    el("grafana-link").href = proto + "//" + host + ":3000/d/student-perf-mlops";
    el("prometheus-link").href = proto + "//" + host + ":9090/graph";
    el("alerts-link").href = proto + "//" + host + ":9090/alerts";
    if (el("grafana-latency-link")) el("grafana-latency-link").href = proto + "//" + host + ":3000/d/student-perf-latency";
  } else {
    if (el("grafana-latency-link")) el("grafana-latency-link").href = "https://steadycandy2312.grafana.net/d/student-perf-latency";
    el("grafana-link").href = "https://steadycandy2312.grafana.net/d/student-perf-mlops";
    el("grafana-link").hidden = false;
    el("prometheus-link").href =
      "https://steadycandy2312.grafana.net/explore?schemaVersion=1&panes=%7B%22prom%22%3A%7B%22datasource%22%3A%22grafanacloud-prom%22%7D%7D";
    el("prometheus-link").hidden = false;
    el("alerts-link").href = "https://steadycandy2312.grafana.net/alerting/list";
    el("alerts-link").textContent = "Alerts";
    el("alerts-link").hidden = false;
  }
  const apiDocsLink = document.querySelector('a.meta-link[href="/docs"]');
  if (apiDocsLink && API_BASE) {
    apiDocsLink.href = API_BASE + "/docs";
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
  el("question").readOnly = value;
}

function setSticky(button, disabled) {
  if (!button) return;
  button.dataset.sticky = disabled ? "1" : "";
  button.disabled = disabled || busy;
}

function setBanner(dotClass, headline, copy) {
  el("drift-dot").className = "dot " + (dotClass || "");
  el("drift-headline").textContent = headline;
  el("drift-explainer-text").textContent = copy;
  el("mlops-error").textContent = "";
}

function clampNum(raw, minVal, maxVal, fallback) {
  const parsed = Number(raw);
  if (!Number.isFinite(parsed)) return fallback;
  return Math.max(minVal, Math.min(maxVal, parsed));
}

function buildFeaturePayload() {
  const attempts = Math.round(clampNum(el("t-attempts").value, 1, 50, 1));
  const hints = Math.round(clampNum(el("t-hints").value, 0, 50, 0));
  const rtSec = clampNum(el("t-rt-sec").value, 0.1, 600, 10);
  const prevAcc = clampNum(el("t-prev-acc").value, 0, 1, 0.5);
  const probDiff = clampNum(el("t-prob-diff").value, 0, 1, 0.5);
  const skillDiff = clampNum(el("t-skill-diff").value, 0, 1, 0.5);
  const opp = Math.round(clampNum(el("t-opp").value, 1, 200, 1));

  const rtMs = rtSec * 1000.0;
  const bottomHint = el("t-bottom-hint").checked ? 1 : 0;
  const isRapidGuess = rtMs < 3000.0 ? 1 : 0;
  const hintRatio = hints > 0 ? Math.min(1.0, hints / Math.max(hints, 3.0)) : 0.0;

  return {
    log_opportunity: Number(Math.log1p(opp).toFixed(4)),
    attempt_count: attempts,
    hint_count: hints,
    bottom_hint: bottomHint,
    hint_ratio: Number(hintRatio.toFixed(4)),
    user_prev_acc: Number(prevAcc.toFixed(4)),
    problem_difficulty: Number(probDiff.toFixed(4)),
    skill_difficulty: Number(skillDiff.toFixed(4)),
    is_skill_unmapped: 0,
    log_response_time: Number(Math.log1p(rtMs).toFixed(4)),
    is_rapid_guess: isRapidGuess,
  };
}

function applyPreset(name) {
  const p = PRESETS[name];
  if (!p) return;
  for (const b of document.querySelectorAll(".seg-btn")) {
    b.classList.toggle("active", b.dataset.preset === name);
  }
  el("t-attempts").value = String(p.attempts);
  el("t-hints").value = String(p.hints);
  el("t-rt-sec").value = String(p.rtSec);
  el("t-prev-acc").value = String(p.prevAcc);
  el("t-prob-diff").value = String(p.probDiff);
  el("t-skill-diff").value = String(p.skillDiff);
  el("t-opp").value = String(p.opp);
  el("t-bottom-hint").checked = p.bottomHint;
}

function clearOutcomeSelection() {
  el("fb-correct").classList.remove("active-outcome");
  el("fb-struggle").classList.remove("active-outcome");
  el("fb-status").textContent = "";
}

function renderLocalXai(pred) {
  const card = el("predict-result");
  card.hidden = false;

  const dot = el("verdict-dot");
  dot.className = "dot " + (pred.needs_intervention ? "warn" : "ok");

  el("predict-badge").textContent = pred.needs_intervention
    ? "Needs Intervention"
    : "On Track (Mastery)";
  const pct = (pred.probability * 100).toFixed(1);
  el("predict-prob").textContent = "P(correct) = " + pct + "%";

  const fill = el("prob-fill");
  fill.style.width = Math.max(2, Math.min(100, Number(pct))) + "%";
  fill.style.background = pred.needs_intervention ? "var(--red)" : "var(--green)";

  const exp = pred.explanation || {};
  el("xai-summary").textContent = exp.summary || "";
  if (exp.scaffolding_mode) {
    el("context-bar").textContent = exp.scaffolding_mode;
  }

  const attrs = exp.attributions || [];
  if (attrs.length > 0) {
    el("xai-full-empty").hidden = true;
    el("xai-full-content").hidden = false;
    const basePct = ((exp.baseline_probability ?? 0) * 100).toFixed(1);
    const sumDelta = attrs.reduce((acc, a) => acc + Number(a.impact || 0), 0) * 100;
    const sign = sumDelta >= 0 ? "+" : "";
    el("xai-equation").textContent =
      "Baseline " + basePct + "% " + sign + sumDelta.toFixed(1) + "% = " + pct + "%";

    const tbody = el("xai-full-tbody");
    tbody.replaceChildren();
    for (const a of attrs) {
      const tr = element("tr");
      const tdLabel = element("td", a.label);
      const tdVal = element("td", String(a.value));
      tdVal.className = "mono";
      const tdBase = element("td", String(a.baseline_value));
      tdBase.className = "mono";

      const delta = Number(a.impact || 0) * 100;
      const tdDelta = element("td", (delta >= 0 ? "+" : "") + delta.toFixed(1) + "%");
      tdDelta.className = "mono";

      const tdBar = element("td");
      const track = element("div");
      track.className = "contrib-track";
      const bar = element("div");
      bar.className = "contrib-fill " + (delta < -0.5 ? "risk" : delta > 0.5 ? "help" : "");
      bar.style.width = Math.min(100, Math.max(4, Math.abs(delta) * 2.2)) + "%";
      track.append(bar);
      tdBar.append(track);

      const tdMeaning = element("td", a.meaning);
      tdMeaning.className = "muted";

      tr.append(tdLabel, tdVal, tdBase, tdDelta, tdBar, tdMeaning);
      tbody.append(tr);
    }
  }
}

async function loadModelExplainabilityOverview() {
  try {
    const info = await apiFetch("/model/info");
    if (info.model_version) {
      el("live-pill").textContent = info.model_version;
    }

    const impMap = info.global_feature_importances || {};
    const entries = Object.entries(impMap).sort((a, b) => b[1] - a[1]);
    const impList = el("global-imp-list");
    if (entries.length > 0) {
      impList.replaceChildren();
      const maxImp = Math.max(...entries.map(e => e[1]), 0.01);
      for (const [feat, val] of entries) {
        const row = element("div");
        row.className = "imp-row";
        const label = featureDescriptions[feat]?.label || feat;
        const nameSpan = element("span", label);
        const track = element("div");
        track.className = "contrib-track";
        const fill = element("div");
        fill.className = "contrib-fill";
        fill.style.width = Math.max(3, (val / maxImp) * 100) + "%";
        track.append(fill);
        const valSpan = element("span", (val * 100).toFixed(1) + "%");
        valSpan.className = "mono";
        row.append(nameSpan, track, valSpan);
        impList.append(row);
      }
    }

    const bm = info.benchmark || {};
    const m = bm.metrics || {};
    const kpiWrap = el("benchmark-kpis");
    if (m.f1_score !== undefined) {
      kpiWrap.replaceChildren();
      const items = [
        ["Test F1", (Number(m.f1_score) * 100).toFixed(2) + "%"],
        ["ROC-AUC", (Number(m.roc_auc) * 100).toFixed(2) + "%"],
        ["Brier Score", Number(bm.brier_score ?? 0).toFixed(4)],
      ];
      for (const [k, v] of items) {
        const box = element("div");
        box.className = "mini-kpi";
        box.append(element("span", k), element("strong", v));
        kpiWrap.append(box);
      }
    }

    const slices = bm.slices || {};
    const slicesBody = el("slices-tbody");
    const sliceEntries = Object.entries(slices);
    if (sliceEntries.length > 0) {
      slicesBody.replaceChildren();
      for (const [sName, sVal] of sliceEntries) {
        const tr = element("tr");
        tr.append(
          element("td", sName.replaceAll("_", " ")),
          element("td", String(sVal.samples)),
          element("td", Number(sVal.f1_score).toFixed(4)),
          element("td", Number(sVal.macro_f1).toFixed(4)),
          element("td", Number(sVal.roc_auc).toFixed(4))
        );
        slicesBody.append(tr);
      }
    }
  } catch (_) {
    // Non-fatal in minimal test fixtures
  }
}

function renderDriftInspector(summary, preserveBanner) {
  if (summary.feature_descriptions) {
    featureDescriptions = summary.feature_descriptions;
  }
  const winRows = summary.window_interactions_count ?? summary.live_interactions_count ?? 0;
  const totRows = summary.live_interactions_count ?? 0;
  el("stat-rows").textContent = winRows + " / " + totRows;
  const storageEl = el("stat-storage-label");
  if (storageEl) {
    storageEl.textContent = summary.storage_backend === "postgres"
      ? "Supabase Postgres (interaction_events)"
      : "data/live/interactions.csv";
  }

  const drift = summary.drift || {};
  const retrain = summary.retrain || {};
  const share = Number(drift.drift_share ?? 0);
  const driftedCount = Number(drift.drifted_features_count ?? 0);
  const totalChecked = Number(drift.total_features_checked || 11);
  const isDrifted = Boolean(drift.dataset_drifted);
  const isModelDrift = Boolean(drift.model_drift?.model_drift_detected);
  lastDriftState = { isDrifted, isModelDrift };

  el("stat-drift").textContent = (share * 100).toFixed(0) + "% (" + driftedCount + "/" + totalChecked + ")";
  el("stat-mdrift").textContent = isModelDrift ? "Degraded" : "OK";

  const runs = retrain.retrain_runs_total ?? 0;
  const gatePass = retrain.quality_gate_passed_checks ?? 42;
  const gateTot = retrain.quality_gate_total_checks ?? 42;
  el("stat-retrains").textContent = runs + " · " + gatePass + "/" + gateTot;

  if (summary.active_model_version) {
    el("live-pill").textContent = summary.active_model_version;
  }

  // Milestone 3: Admin auth bar & Shadow Challenger status bar
  const adminBar = el("admin-auth-bar");
  if (adminBar) {
    adminBar.hidden = !summary.admin_auth_enabled;
    const savedKey = sessionStorage.getItem("mlops_admin_key") || "";
    if (el("admin-key-status")) {
      el("admin-key-status").textContent = savedKey ? "Unlocked" : "Required for ops";
    }
  }
  const shadowBar = el("shadow-status-bar");
  const shadow = summary.shadow || {};
  if (shadowBar) {
    shadowBar.hidden = !shadow.active;
    if (shadow.active && el("shadow-summary-text")) {
      const disPct = (Number(shadow.shadow_disagreement_rate || 0) * 100).toFixed(1);
      const cF1 = Number(shadow.challenger_live_f1 || 0).toFixed(3);
      const pF1 = Number(shadow.champion_live_f1 || 0).toFixed(3);
      el("shadow-summary-text").textContent =
        (shadow.challenger_version || "challenger") +
        " · scored " + (shadow.predictions_scored || 0) +
        " · disagree " + disPct + "%" +
        " · live F1 " + cF1 + " vs " + pF1;
    }
  }

  renderDriftVerdict(summary.drift_narrative, drift, winRows);
  const details = drift.feature_details || {};
  renderFeatureGrid(details);
  renderDriftTable(details);
  el("drift-table-caption").textContent = winRows > 0
    ? "Comparing " + winRows + " live rows with the training reference. Most-shifted features come first."
    : (retrain.promoted
        ? "Showing the last check. The window is empty after promoting " + (retrain.active_model_version || "the retrained model") + "."
        : "Live window compared with the training reference. Most-shifted features come first.");
}

function clearDriftDetails(messageText) {
  const grid = el("feature-grid");
  if (grid) {
    const p = element("p", messageText);
    p.className = "empty-cell";
    grid.replaceChildren(p);
  }
  const tbody = el("drift-tbody");
  if (tbody) {
    const tr = element("tr");
    const td = element("td", messageText);
    td.colSpan = 7;
    td.className = "empty-cell";
    tr.append(td);
    tbody.replaceChildren(tr);
  }
}

const VERDICT_LABELS = {
  no_data: "No check yet",
  stable: "Stable",
  watch: "Minor shift",
  input_drift: "Input drift",
  performance_drift: "Performance drift",
};

function renderDriftVerdict(narrative, drift, winRows) {
  const card = el("drift-verdict");
  if (!card || !narrative) return;
  card.dataset.status = narrative.status || "no_data";
  el("verdict-badge-text").textContent = VERDICT_LABELS[narrative.status] || narrative.status;
  el("verdict-headline").textContent = narrative.headline || "";
  el("verdict-summary").textContent = narrative.summary || "";
  el("verdict-next").textContent = narrative.recommendation || "";
  const list = el("verdict-reasons");
  list.replaceChildren(...(narrative.reasons || []).map(r => element("li", r)));
  list.hidden = !(narrative.reasons || []).length;
  const meta = [];
  if (drift && drift.timestamp) {
    const when = new Date(drift.timestamp);
    if (!Number.isNaN(when.getTime())) meta.push("Checked " + when.toLocaleTimeString());
  }
  if (drift && drift.tag) meta.push(friendlyCheckTag(drift.tag));
  if (winRows) meta.push(winRows + " live rows");
  el("verdict-meta").textContent = meta.join(" · ");
}

function friendlyCheckTag(tag) {
  if (tag.startsWith("sim_")) return "after simulated " + tag.slice(4) + " batch";
  if (tag === "manual_window_check") return "manual check";
  if (tag === "retrain_check") return "pre-retrain check";
  if (tag.startsWith("post_retrain")) return "post-retrain check";
  return tag;
}

function sortedFeatureKeys(details) {
  return Object.keys(details).sort((a, b) => {
    const da = details[a], db = details[b];
    if (Boolean(db.drifted) !== Boolean(da.drifted)) return db.drifted ? 1 : -1;
    return Number(db.ks_stat ?? db.drift_score ?? 0) - Number(da.ks_stat ?? da.drift_score ?? 0);
  });
}

function formatPValue(p) {
  if (p === undefined || p === null) return "—";
  return p < 0.001 ? "< 0.001" : Number(p).toFixed(3);
}

const IMPACT_COPY = {
  toward_struggling: "↓ pushes predictions toward struggling",
  toward_mastery: "↑ pushes predictions toward mastery",
  neutral: "changed, direction-neutral",
  none: "no meaningful change",
};

function renderMiniHist(hist) {
  const wrap = element("div");
  wrap.className = "mini-hist" + (hist.binary ? " binary" : "");
  const ref = hist.reference || [];
  const live = hist.live || [];
  const peak = Math.max(0.0001, ...ref, ...live);
  ref.forEach((r, i) => {
    const bin = element("div");
    bin.className = "bin";
    const rb = element("span");
    rb.className = "bar ref";
    rb.style.height = Math.round((r / peak) * 100) + "%";
    const lb = element("span");
    lb.className = "bar live";
    lb.style.height = Math.round(((live[i] || 0) / peak) * 100) + "%";
    bin.title = (hist.labels?.[i] ?? "") + " · training " + Math.round(r * 100) + "% · live " + Math.round((live[i] || 0) * 100) + "%";
    bin.append(rb, lb);
    wrap.append(bin);
  });
  const axis = element("div");
  axis.className = "hist-axis";
  const labels = hist.labels || [];
  if (hist.binary) {
    axis.append(element("span", "No (0)"), element("span", "Yes (1)"));
  } else if (labels.length) {
    axis.append(element("span", "low"), element("span", "value →"), element("span", "high"));
  }
  const box = element("div");
  box.append(wrap, axis);
  return box;
}

function renderFeatureGrid(details) {
  const grid = el("feature-grid");
  if (!grid) return;
  const keys = sortedFeatureKeys(details);
  if (!keys.length) return;
  grid.replaceChildren();
  for (const feat of keys) {
    const info = details[feat];
    const ks = Number(info.ks_stat ?? info.drift_score ?? 0);
    const meaningful = info.impact && info.impact !== "none";
    const card = element("article");
    card.className = "feat-card" + (info.drifted ? " is-drifted" : "");

    const head = element("div");
    head.className = "feat-head";
    const nameBox = element("div");
    const name = element("div", info.name || featureDescriptions[feat]?.label || feat);
    name.className = "feat-name";
    const code = element("code", feat);
    code.className = "feat-code";
    nameBox.append(name, code);
    const pill = element("span");
    pill.className = "status-pill";
    const dot = element("span");
    dot.className = "dot " + (info.drifted ? "warn" : (meaningful ? "" : "ok"));
    pill.append(dot, element("span", info.drifted ? "Drifted" : (meaningful ? "Shifted" : "Stable")));
    head.append(nameBox, pill);
    card.append(head);

    const sentence = element("p", info.explanation || featureDescriptions[feat]?.meaning || "");
    sentence.className = "feat-sentence";
    card.append(sentence);

    if (info.ref_display !== undefined) {
      const cmp = element("div");
      cmp.className = "feat-compare";
      const a = element("span", "Training ");
      a.append(element("strong", info.ref_display));
      const b = element("span", "Live ");
      b.append(element("strong", info.cur_display));
      cmp.append(a, element("span", "→"), b);
      card.append(cmp);
    }

    if (info.histogram) card.append(renderMiniHist(info.histogram));

    const meter = element("div");
    meter.className = "ks-meter";
    meter.title = "KS statistic " + ks.toFixed(2) + " (0 = identical, 1 = no overlap). Tick = 0.10 threshold.";
    const fill = element("div");
    fill.className = "ks-fill";
    fill.style.width = Math.max(2, Math.min(100, ks * 100)) + "%";
    const tick = element("span");
    tick.className = "ks-threshold";
    tick.style.left = "10%";
    meter.append(fill, tick);
    card.append(meter);

    const foot = element("div");
    foot.className = "feat-foot";
    foot.append(
      element("span", "KS " + ks.toFixed(2) + (info.strength ? " (" + info.strength + ")" : "") + " · p " + formatPValue(info.p_value))
    );
    const impact = element("span", IMPACT_COPY[info.impact] || "");
    if (info.impact === "toward_struggling" || info.impact === "toward_mastery") impact.className = "impact-tag";
    foot.append(impact);
    card.append(foot);
    grid.append(card);
  }
}

function renderDriftTable(details) {
  const tbody = el("drift-tbody");
  const keys = sortedFeatureKeys(details);
  if (!tbody || !keys.length) return;
  tbody.replaceChildren();
  for (const feat of keys) {
    const info = details[feat];
    const deltaNum = Number(info.delta || 0);
    const tdStatus = element("td");
    const pill = element("span");
    pill.className = "status-pill";
    const d = element("span");
    d.className = "dot " + (info.drifted ? "warn" : "ok");
    pill.append(d, element("span", info.drifted ? "Drifted" : "OK"));
    tdStatus.append(pill);
    const tr = element("tr");
    tr.append(
      element("td", feat),
      element("td", info.ref_display ?? Number(info.ref_mean).toFixed(3)),
      element("td", info.cur_display ?? Number(info.cur_mean).toFixed(3)),
      element("td", (deltaNum >= 0 ? "+" : "") + deltaNum.toFixed(3)),
      element("td", Number(info.ks_stat ?? info.drift_score ?? 0).toFixed(3)),
      element("td", formatPValue(info.p_value)),
      tdStatus
    );
    tbody.append(tr);
  }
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
        setAssessmentMode("live");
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
        "Give me the direct answer to quiz item 3 (tests Socratic guardrail)",
      ];
  el("starters").replaceChildren(...starters.map(text => {
    const button = element("button", text);
    button.type = "button";
    button.onclick = () => {
      el("question").value = text.replace(" (tests Socratic guardrail)", "");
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

async function askTutorQuestion(questionText) {
  el("welcome").hidden = true;
  const sent = message("user", questionText);
  el("ask-status").textContent = "Retrieving context and generating response…";
  try {
    const reply = await apiFetch("/tutor/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: questionText,
        document_id: active.id || null,
        history: turns.slice(-3),
        student_context: latestTelemetryContext,
      }),
    });
    showSources(message("assistant", reply.answer), reply.sources);
    turns.push({ question: questionText, answer: reply.answer.slice(0, 4000) });
    el("question").value = "";
    el("ask-status").textContent = "";
    el("reset").hidden = false;
  } catch (error) {
    sent.remove();
    el("welcome").hidden = turns.length > 0;
    el("ask-status").textContent = error.message;
  }
}

async function refreshTelemetrySummary(preserveBanner) {
  try {
    const summary = await apiFetch("/telemetry/summary");
    renderDriftInspector(summary, Boolean(preserveBanner));
  } catch (_) {
    // Non-fatal in minimal test fixtures
  }
}

for (const btn of document.querySelectorAll(".seg-btn")) {
  btn.onclick = () => applyPreset(btn.dataset.preset);
}

if (el("t-skill") && el("t-question")) {
  el("t-skill").onchange = () => {
    const q = SKILL_PROMPTS[el("t-skill").value];
    if (q) el("t-question").value = q;
  };
}

el("telemetry-form").onsubmit = async event => {
  event.preventDefault();
  if (busy) return;
  lock(true);
  clearOutcomeSelection();
  try {
    const features = buildFeaturePayload();
    latestFeaturesPayload = features;
    const skillName = el("t-skill").value;
    const pred = await apiFetch("/predict/explain", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(features),
    });
    latestInteractionId = pred.interaction_id || null;

    latestTelemetryContext = {
      skill_name: skillName,
      needs_intervention: pred.needs_intervention,
      prediction: pred.prediction,
      probability: pred.probability,
      confidence: pred.confidence,
      attempt_count: features.attempt_count,
      hint_count: features.hint_count,
      bottom_hint: features.bottom_hint,
      hint_ratio: features.hint_ratio,
      user_prev_acc: features.user_prev_acc,
      is_rapid_guess: features.is_rapid_guess,
    };

    renderLocalXai(pred);
    await refreshTelemetrySummary();

    if (pred.needs_intervention && el("t-auto-intervene").checked) {
      el("welcome").hidden = true;
      message(
        "system-alert",
        "Attempt flagged for intervention (P(correct) = " +
          (pred.probability * 100).toFixed(1) +
          "%). Routing student context to Socratic tutor.",
        "Intervention Triggered"
      );
      const customQ = (el("t-question")?.value || "").trim();
      const autoQuestion = customQ || SKILL_PROMPTS[skillName] || "Can you guide me step by step on this topic?";
      await askTutorQuestion(autoQuestion);
    }
  } catch (error) {
    el("ask-status").textContent = error.message;
  } finally {
    lock(false);
  }
};

async function submitOutcome(correctVal) {
  if (busy || !latestFeaturesPayload) return;
  lock(true);
  try {
    const res = await apiFetch("/telemetry/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        features: latestFeaturesPayload,
        correct: correctVal,
        skill_name: el("t-skill").value,
        session_id: latestInteractionId,
        source: "tutor_ui",
      }),
    });
    el("fb-correct").classList.toggle("active-outcome", correctVal === 1);
    el("fb-struggle").classList.toggle("active-outcome", correctVal === 0);
    el("fb-status").textContent =
      "Outcome set to " + (correctVal === 1 ? "Solved (1)" : "Struggled (0)") +
      " · Active window: " + res.window_live_rows + " (" + res.labeled_live_rows + " labeled)";
    await refreshTelemetrySummary(true);
  } catch (error) {
    el("fb-status").textContent = error.message;
  } finally {
    lock(false);
  }
}

el("fb-correct").onclick = () => submitOutcome(1);
el("fb-struggle").onclick = () => submitOutcome(0);

for (const simBtn of document.querySelectorAll(".sim-btn")) {
  simBtn.onclick = async () => {
    if (busy) return;
    lock(true);
    const profile = simBtn.dataset.profile;
    const count = Number(simBtn.dataset.count) || 80;
    setBanner("", "Sending " + count + " " + profile + " students…", "Scoring each attempt, then comparing all 11 features with the training data.");
    try {
      const res = await apiFetch("/telemetry/simulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          profile,
          count,
          seed: Math.floor(Math.random() * 1000000),
          run_drift_check: true,
          trigger_retrain: false,
        }),
      });
      await refreshTelemetrySummary(false);
      const nDrift = Math.round(Number(res.drift_share || 0) * 11);
      const verdict = res.model_drift_detected
        ? "accuracy dropped (performance drift)"
        : res.dataset_drifted
          ? nDrift + " of 11 features drifted (input drift)"
          : nDrift
            ? nDrift + " of 11 features shifted, below the alarm threshold"
            : "no drift";
      setBanner(
        res.dataset_drifted || res.model_drift_detected ? "warn" : "ok",
        "Added " + res.generated_rows + " " + profile + " rows: " + verdict,
        res.window_live_rows + " rows in the live window, " + Math.round((res.intervention_rate || 0) * 100) +
          "% of this batch flagged for tutor help. See the verdict above and the feature cards below for why."
      );
    } catch (error) {
      el("mlops-error").textContent = error.message;
    } finally {
      lock(false);
    }
  };
}

el("check-drift-btn").onclick = async () => {
  if (busy) return;
  lock(true);
  setBanner("", "Checking your logged quiz attempts…", "Comparing all 11 features with the training data, plus accuracy if attempts are labelled.");
  try {
    const res = await apiFetch("/telemetry/check-drift", { method: "POST" });
    await refreshTelemetrySummary(false);
    setBanner(
      res.dataset_drifted || res.model_drift_detected ? "warn" : "ok",
      "Checked " + res.window_rows + " attempts: " + res.drifted_features_count + " of 11 features drifted",
      res.model_drift_detected
        ? "Accuracy also dropped on labelled attempts. Retraining is recommended."
        : "Accuracy is " + (res.labeled_window_rows >= 5 ? "holding on labelled attempts." : "not checked yet (needs 5 or more labelled attempts).")
    );
  } catch (error) {
    el("mlops-error").textContent = error.message;
  } finally {
    lock(false);
  }
};

if (el("save-admin-key-btn")) {
  el("save-admin-key-btn").onclick = () => {
    const val = (el("admin-key-input")?.value || "").trim();
    if (val) {
      sessionStorage.setItem("mlops_admin_key", val);
      el("admin-key-input").value = "";
      if (el("admin-key-status")) el("admin-key-status").textContent = "Unlocked";
      el("mlops-error").textContent = "";
    }
  };
}

if (el("retrain-shadow-btn")) {
  el("retrain-shadow-btn").onclick = async () => {
    if (busy) return;
    lock(true);
    const autoTriggered = lastDriftState.isDrifted || lastDriftState.isModelDrift;
    setBanner(
      "",
      "Retraining in the background…",
      "Training a challenger off the request path. If it passes the 42-check gate it runs in Shadow mode: it scores live traffic but serves no one until you promote it."
    );
    try {
      const job = await apiFetch("/model/retrain", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          force: !autoTriggered,
          async_mode: true,
          deploy_as_shadow: true,
          hot_reload: false,
        }),
      });
      // Poll background job status until completed or failed
      let cur = job;
      for (let i = 0; i < 90; i++) {
        if (cur.status === "completed" || cur.status === "failed") break;
        await new Promise(r => setTimeout(r, 1000));
        cur = await apiFetch("/model/retrain/jobs/" + encodeURIComponent(job.job_id));
      }
      if (cur.status === "failed") {
        throw new Error(cur.error || "Async retrain job failed");
      }
      await Promise.all([refreshTelemetrySummary(true), loadModelExplainabilityOverview()]);
      setBanner(
        "ok",
        cur.result?.quality_gate_passed === false
          ? "Challenger rejected by the quality gate"
          : "Shadow challenger ready (" + (cur.result?.active_model_version || "challenger") + ")",
        cur.result?.quality_gate_passed === false
          ? "It passed only " + (cur.result?.quality_gate_passed_checks ?? "?") + "/" + (cur.result?.quality_gate_total_checks ?? 42) + " checks, so the current model keeps serving."
          : "Passed the quality gate and was saved to " + (cur.result?.artifact_upload?.backend || "local") +
            " storage. It now scores live traffic silently. Compare it in step 3, then Promote when you're happy."
      );
    } catch (error) {
      el("mlops-error").textContent = error.message;
    } finally {
      lock(false);
    }
  };
}

if (el("promote-shadow-btn")) {
  el("promote-shadow-btn").onclick = async () => {
    if (busy) return;
    lock(true);
    try {
      const res = await apiFetch("/model/shadow/promote", { method: "POST" });
      await Promise.all([refreshTelemetrySummary(true), loadModelExplainabilityOverview()]);
      setBanner(
        "ok",
        "Challenger promoted (" + (res.reload_result?.active_version || "promoted") + ")",
        "It now serves 100% of traffic, swapped with zero downtime. Baseline v2 is untouched: Rollback restores it instantly."
      );
    } catch (error) {
      el("mlops-error").textContent = error.message;
    } finally {
      lock(false);
    }
  };
}

if (el("clear-shadow-btn")) {
  el("clear-shadow-btn").onclick = async () => {
    if (busy) return;
    lock(true);
    try {
      await apiFetch("/model/shadow/clear", { method: "POST" });
      await refreshTelemetrySummary(true);
    } catch (error) {
      el("mlops-error").textContent = error.message;
    } finally {
      lock(false);
    }
  };
}

el("retrain-btn").onclick = async () => {
  if (busy) return;
  lock(true);
  const autoTriggered = lastDriftState.isDrifted || lastDriftState.isModelDrift;
  setBanner(
    "",
    "Retraining and running the 42-check gate…",
    "Training on the training data plus the live window. If the candidate passes, it replaces the live model with zero downtime."
  );
  try {
    const res = await apiFetch("/model/retrain", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ force: !autoTriggered, hot_reload: true }),
    });
    await Promise.all([refreshTelemetrySummary(true), loadModelExplainabilityOverview()]);
    const gate = (res.quality_gate_passed_checks ?? "?") + "/" + (res.quality_gate_total_checks ?? 42);
    if (res.promoted) {
      setBanner("ok", "New model live: " + res.active_model_version,
        "Passed " + gate + " checks (test F1 " + Number(res.candidate_f1 || 0).toFixed(3) + "). The live window was reset. Re-send a Drifted batch to confirm drift is now lower.");
    } else if (res.status === "gate_failed") {
      setBanner("warn", "Retrain blocked by the quality gate (" + gate + ")", "The current model keeps serving. The candidate was not good enough to replace it.");
    } else if (res.status === "skipped_no_drift") {
      setBanner("", "Retrain skipped: no drift to fix", "The live window matches the training data, so there is nothing to adapt to. Send a Drifted batch first.");
    } else {
      setBanner("", "Retrain finished: " + (res.status || "done"), "The candidate passed the gate but did not beat the current model, so it was kept as a challenger.");
    }
  } catch (error) {
    el("mlops-error").textContent = error.message;
  } finally {
    lock(false);
  }
};

el("rollback-btn").onclick = async () => {
  if (busy) return;
  lock(true);
  try {
    const res = await apiFetch("/model/reload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_path: "models/baseline_model.pkl" }),
    });
    await Promise.all([refreshTelemetrySummary(true), loadModelExplainabilityOverview()]);
    setBanner(
      "ok",
      "Rolled back to " + res.active_version,
      "The original baseline model (models/baseline_model.pkl) is serving again, swapped with zero downtime."
    );
  } catch (error) {
    el("mlops-error").textContent = error.message;
  } finally {
    lock(false);
  }
};

el("reset-demo-btn").onclick = async () => {
  if (busy) return;
  lock(true);
  try {
    await apiFetch("/telemetry/reset?rollback_to_baseline=true", { method: "POST" });
    clearDriftDetails("Window cleared. Send a batch in step 1 to compare features again.");
    await Promise.all([refreshTelemetrySummary(true), loadModelExplainabilityOverview()]);
    setBanner(
      "",
      "Window reset",
      "Cleared live rows and drift history, and restored the baseline model (random_forest_baseline_v2)."
    );
  } catch (error) {
    el("mlops-error").textContent = error.message;
  } finally {
    lock(false);
  }
};

el("full-reset-btn").onclick = async () => {
  if (busy) return;
  lock(true);
  try {
    await apiFetch(
      "/telemetry/reset?rollback_to_baseline=true&include_students=true&include_pdfs=true&include_demo_artifacts=true",
      { method: "POST" }
    );
    books = [];
    stopLpTimer(false);
    lpItems = [];
    setQuizView("idle");
    setLpSetupNote("");
    if (el("lp-skill-filter")) el("lp-skill-filter").value = "";
    select(curriculum);
    clearDriftDetails("Full demo reset complete. Send a batch in step 1 to begin.");
    await Promise.all([refreshTelemetrySummary(true), loadModelExplainabilityOverview()]);
    setBanner(
      "",
      "Full Demo Reset Complete",
      "Cleared live rows, drift and retrain history, demo students, uploaded PDFs and their quizzes, and retrained models. The baseline model is serving."
    );
  } catch (error) {
    el("mlops-error").textContent = error.message;
  } finally {
    lock(false);
  }
};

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
  if (busy || !question) return;
  lock(true);
  try {
    await askTutorQuestion(question);
  } finally {
    lock(false);
    el("question").focus();
  }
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

function setAssessmentMode(mode) {
  const isLive = mode === "live";
  const livePanel = el("live-practice-panel");
  const manualPanel = el("manual-inspector-panel");
  if (livePanel) livePanel.hidden = !isLive;
  if (manualPanel) manualPanel.hidden = isLive;
  for (const btn of document.querySelectorAll(".mode-btn")) {
    btn.classList.toggle("active", btn.dataset.mode === mode);
  }
}

for (const btn of document.querySelectorAll(".mode-btn")) {
  btn.onclick = () => setAssessmentMode(btn.dataset.mode);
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
    askBtn.onclick = async () => {
      if (busy || !manualTutorPrompt) return;
      askBtn.hidden = true;
      lock(true);
      try {
        el("welcome").hidden = true;
        const conv = el("conversation");
        await askTutorQuestion(manualTutorPrompt);
        if (conv) conv.scrollTop = conv.scrollHeight;
      } finally {
        lock(false);
      }
    };
  }
}

if (el("lp-open-xai-btn")) {
  el("lp-open-xai-btn").onclick = () => switchTab("explain");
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

      // Updates Tab 2 Shapley table (#predict-result stays hidden inside #manual-inspector-panel)
      renderLocalXai(res);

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
            el("t-auto-intervene").checked ? null : res.suggested_tutor_prompt
          );
          const tasks = [refreshTelemetrySummary(false)];
          if (res.suggested_tutor_prompt && el("t-auto-intervene").checked) {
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
            tasks.push(
              askTutorQuestion(res.suggested_tutor_prompt).then(() => {
                if (conv) conv.scrollTop = conv.scrollHeight;
              })
            );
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

// ---------------------------------------------------------------------------
// API latency tab (live, polls only while visible)
// ---------------------------------------------------------------------------

const ROUTE_LABELS = {
  "POST /predict": "Prediction",
  "POST /predict/explain": "Prediction + Shapley explanation",
  "POST /predict/batch": "Batch prediction",
  "GET /health": "Health check",
  "POST /assessment/start": "Quiz: start question",
  "POST /assessment/hint": "Quiz: reveal hint",
  "POST /assessment/submit": "Quiz: submit answer",
  "GET /assessment/items": "Quiz: list questions",
  "POST /tutor/ask": "Socratic tutor answer (RAG + Gemini)",
  "GET /tutor/documents": "Course library: list PDFs",
  "POST /tutor/documents": "Course library: upload PDF + frame quiz",
  "GET /telemetry/summary": "Drift console summary",
  "POST /telemetry/simulate": "Simulate traffic + drift check",
  "POST /telemetry/check-drift": "Drift check on quiz attempts",
  "POST /telemetry/feedback": "Record outcome label",
  "POST /model/retrain": "Retrain",
  "POST /model/reload": "Model reload / rollback",
  "GET /model/info": "Active model info",
  "GET /features/student/{student_id}": "Student feature-store lookup",
};

const COMPONENT_LABELS = {
  predict: "Random Forest scoring",
  predict_explain: "Scoring + Shapley attribution",
  predict_batch: "Batch scoring",
  assessment_submit: "Quiz answer → 11 features → score",
  tutor_ask: "Tutor retrieval + Gemini generation",
  db_query: "Postgres query (pooled connection)",
};

let latencyTimer = null;

function fmtMs(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  if (n >= 10000) return (n / 1000).toFixed(1) + " s";
  if (n >= 100) return n.toFixed(0) + " ms";
  return n.toFixed(1) + " ms";
}

function renderLatencyRows(tbodyId, entries, labels, emptyText) {
  const tbody = el(tbodyId);
  if (!tbody) return;
  const keys = Object.keys(entries).sort((a, b) => (entries[b].count || 0) - (entries[a].count || 0));
  if (!keys.length) {
    const tr = element("tr");
    const td = element("td", emptyText);
    td.colSpan = 7;
    td.className = "empty-cell";
    tr.append(td);
    tbody.replaceChildren(tr);
    return;
  }
  tbody.replaceChildren();
  for (const key of keys) {
    const st = entries[key];
    const tr = element("tr");
    const nameTd = element("td");
    const nameBox = element("div");
    nameBox.className = "route-name";
    nameBox.append(element("span", labels[key] || key), element("code", key));
    nameTd.append(nameBox);
    tr.append(nameTd);
    for (const val of [st.count, fmtMs(st.p50_ms), fmtMs(st.p95_ms), fmtMs(st.p99_ms), fmtMs(st.last_ms)]) {
      const td = element("td", String(val));
      td.className = "num";
      tr.append(td);
    }
    const target = Number(st.sla_p95_ms || 0);
    const slaTd = element("td");
    const cell = element("div");
    cell.className = "sla-cell";
    const track = element("div");
    track.className = "sla-track";
    // Scale so the target sits at 2/3 of the bar; overshoot stays visible
    const scale = target > 0 ? target * 1.5 : Math.max(Number(st.p95_ms) * 1.2, 1);
    const fill = element("div");
    fill.className = "sla-fill" + (st.within_sla === false ? " over" : "");
    fill.style.width = Math.max(2, Math.min(100, (Number(st.p95_ms) / scale) * 100)) + "%";
    const tick = element("span");
    tick.className = "sla-tick";
    tick.style.left = (target > 0 ? (target / scale) * 100 : 100) + "%";
    track.append(fill, tick);
    const verdict = element("span", (st.within_sla === false ? "over " : "≤ ") + fmtMs(target));
    verdict.className = "muted-xs";
    cell.append(track, verdict);
    slaTd.append(cell);
    tr.append(slaTd);
    tbody.append(tr);
  }
}

async function refreshLatency() {
  try {
    const res = await apiFetch("/latency/summary");
    renderLatencyRows("latency-routes", res.routes || {}, ROUTE_LABELS, "No requests recorded yet. Run the probe or use the app.");
    renderLatencyRows("latency-components", res.components || {}, COMPONENT_LABELS, "No samples yet.");
  } catch (_) {
    // Non-fatal: keep last render
  }
}

function onTabShown(tabName) {
  if (latencyTimer) {
    clearInterval(latencyTimer);
    latencyTimer = null;
  }
  if (tabName === "latency") {
    refreshLatency();
    latencyTimer = setInterval(() => {
      if (!document.hidden) refreshLatency();
    }, 2000);
  } else if (tabName === "drift") {
    refreshTelemetrySummary(true);
  }
}

function percentile(values, q) {
  if (!values.length) return NaN;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((q / 100) * sorted.length) - 1));
  return sorted[idx];
}

async function timedFetch(url, options) {
  const t0 = performance.now();
  await apiFetch(url, options);
  return performance.now() - t0;
}

if (el("latency-probe-btn")) {
  el("latency-probe-btn").onclick = async () => {
    if (busy) return;
    lock(true);
    const status = el("latency-probe-status");
    const baseline = {};
    for (const [k, meta] of Object.entries(featureDescriptions)) baseline[k] = Number(meta.baseline);
    const probes = [
      { label: "Prediction + Shapley", url: "/predict/explain?log_interaction=false", n: 15, opts: () => ({
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(baseline) }) },
      { label: "Health check", url: "/health", n: 10, opts: () => ({}) },
      { label: "Quiz question list", url: "/assessment/items", n: 5, opts: () => ({}) },
    ];
    const results = [];
    try {
      if (!Object.keys(baseline).length) throw new Error("Feature metadata not loaded yet. Open the Drift tab once, then retry.");
      let done = 0;
      const total = probes.reduce((a, p) => a + p.n, 0);
      for (const probe of probes) {
        const times = [];
        for (let i = 0; i < probe.n; i++) {
          times.push(await timedFetch(probe.url, probe.opts()));
          done += 1;
          status.textContent = "Probing… " + done + "/" + total;
        }
        results.push({ label: probe.label, p50: percentile(times, 50), p95: percentile(times, 95) });
      }
      await refreshLatency();
      const lat = await apiFetch("/latency/summary");
      const serverP95 = {
        "Prediction + Shapley": lat.routes?.["POST /predict/explain"]?.p95_ms,
        "Health check": lat.routes?.["GET /health"]?.p95_ms,
        "Quiz question list": lat.routes?.["GET /assessment/items"]?.p95_ms,
      };
      const box = el("latency-probe-results");
      box.replaceChildren(...results.map(r => {
        const card = element("div");
        card.className = "card kpi-card";
        const lbl = element("span", r.label);
        lbl.className = "kpi-label";
        const val = element("strong", fmtMs(r.p95));
        val.className = "kpi-value";
        const sub = element("span", "round-trip p95 (p50 " + fmtMs(r.p50) + ") · server p95 " + fmtMs(serverP95[r.label]));
        sub.className = "muted-xs";
        card.append(lbl, val, sub);
        return card;
      }));
      box.hidden = false;
      status.textContent = "Done. Round trip = network + server. The gap between the two numbers is network and TLS overhead (plus a cold start if the container was asleep).";
    } catch (error) {
      status.textContent = "Probe failed: " + error.message;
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
  refreshTelemetrySummary(false),
  initLivePractice(),
]).then(() => loadModelExplainabilityOverview()).finally(() => lock(false));
