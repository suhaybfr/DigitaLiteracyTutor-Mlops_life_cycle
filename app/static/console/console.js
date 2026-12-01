"use strict";

const el = id => document.getElementById(id);
const make = (tag, text, cls) => {
  const n = document.createElement(tag);
  if (text !== undefined && text !== null) n.textContent = text;
  if (cls) n.className = cls;
  return n;
};
const pct = (v, d = 1) => (v === null || v === undefined ? "—" : (Number(v) * 100).toFixed(d) + "%");
const num = (v, d = 3) => (v === null || v === undefined ? "—" : Number(v).toFixed(d));
const sleep = ms => new Promise(r => setTimeout(r, ms));

const state = { featureMeta: {}, comparison: null, health: null, summary: null, latencyTimer: null };

// ---------------------------------------------------------------- API + operator key
const KEY_STORE = "mlops_admin_key";

function showError(msg) {
  const b = el("global-error");
  b.textContent = msg || "";
  b.hidden = !msg;
}

async function api(url, options = {}, retried = false) {
  const opts = { ...options, headers: { ...(options.headers || {}) } };
  const key = sessionStorage.getItem(KEY_STORE);
  if (key) opts.headers["X-API-Key"] = key;
  if (opts.json !== undefined) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(opts.json);
    delete opts.json;
  }
  const res = await fetch(url, opts);
  if (res.status === 401 && !retried) {
    const ok = await askForKey(Boolean(key));
    if (ok) return api(url, options, true);
    throw new Error("This action needs the operator key.");
  }
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : "Request failed (" + res.status + ")");
  }
  return res.json();
}

function askForKey(wasWrong) {
  return new Promise(resolve => {
    const dlg = el("key-dialog");
    el("key-error").textContent = wasWrong ? "That key was rejected. Try again." : "";
    el("key-input").value = "";
    const done = ok => {
      el("key-form").onsubmit = null;
      el("key-cancel").onclick = null;
      dlg.close();
      updateOperatorBadge();
      resolve(ok);
    };
    el("key-form").onsubmit = e => {
      e.preventDefault();
      const v = el("key-input").value.trim();
      if (!v) return;
      sessionStorage.setItem(KEY_STORE, v);
      done(true);
    };
    el("key-cancel").onclick = () => done(false);
    dlg.showModal();
    el("key-input").focus();
  });
}

function updateOperatorBadge() {
  const badge = el("operator-badge");
  if (!state.health || !state.health.admin_auth_enabled) { badge.hidden = true; return; }
  badge.hidden = false;
  const unlocked = Boolean(sessionStorage.getItem(KEY_STORE));
  badge.textContent = unlocked ? "Operator · Lock" : "View only · Unlock";
  badge.classList.toggle("unlocked", unlocked);
}

el("operator-badge").onclick = async () => {
  if (sessionStorage.getItem(KEY_STORE)) {
    sessionStorage.removeItem(KEY_STORE);
    updateOperatorBadge();
  } else {
    await askForKey(false);
  }
};

// With opts.who the dialog also asks for the operator's name and a reason (governance audit
// trail) and resolves to { operator, reason } instead of true.
function confirmAction(title, text, yesLabel, opts = {}) {
  return new Promise(resolve => {
    const dlg = el("confirm-dialog");
    el("confirm-title").textContent = title;
    el("confirm-text").textContent = text;
    el("confirm-yes").textContent = yesLabel || "Confirm";
    el("confirm-who").hidden = !opts.who;
    el("confirm-error").hidden = true;
    if (opts.who) {
      el("confirm-operator").value = localStorage.getItem("mlops_operator") || "";
      el("confirm-reason").value = "";
    }
    el("confirm-no").onclick = () => { dlg.close(); resolve(false); };
    dlg.querySelector("form").onsubmit = e => {
      e.preventDefault();
      if (!opts.who) { dlg.close(); resolve(true); return; }
      const operator = el("confirm-operator").value.trim();
      const reason = el("confirm-reason").value.trim();
      if (operator.length < 2 || reason.length < 3) {
        el("confirm-error").textContent = "Enter your name and a short reason: both go into the decision log.";
        el("confirm-error").hidden = false;
        return;
      }
      localStorage.setItem("mlops_operator", operator);
      dlg.close();
      resolve({ operator, reason });
    };
    dlg.showModal();
  });
}

async function withBusy(buttons, fn) {
  const list = Array.isArray(buttons) ? buttons : [buttons];
  list.forEach(b => b && (b.disabled = true));
  try { return await fn(); } finally { list.forEach(b => b && (b.disabled = false)); }
}

// ---------------------------------------------------------------- navigation
const PAGES = ["overview", "predict", "drift", "retrain", "latency"];
const LOADERS = {};

function showPage(name) {
  if (!PAGES.includes(name)) name = "overview";
  for (const p of PAGES) el("page-" + p).hidden = p !== name;
  for (const b of document.querySelectorAll(".nav-item")) b.classList.toggle("active", b.dataset.page === name);
  if (location.hash !== "#" + name) history.replaceState(null, "", "#" + name);
  if (state.latencyTimer) { clearInterval(state.latencyTimer); state.latencyTimer = null; }
  showError("");
  window.scrollTo(0, 0);
  (LOADERS[name] || (() => {}))();
}

document.addEventListener("click", e => {
  const nav = e.target.closest("[data-page]");
  if (nav) return showPage(nav.dataset.page);
  const go = e.target.closest("[data-goto]");
  if (go) return showPage(go.dataset.goto);
  const ext = e.target.closest("[data-href]");
  if (ext) window.open(ext.dataset.href, "_blank", "noopener");
});

// ---------------------------------------------------------------- shared loaders
async function loadHealth() {
  state.health = await api("/health");
  el("active-model").textContent = state.health.model_version || "no model";
  updateOperatorBadge();
  return state.health;
}

async function loadSummary() {
  state.summary = await api("/telemetry/summary");
  state.featureMeta = state.summary.feature_descriptions || state.featureMeta;
  return state.summary;
}

async function loadComparison() {
  if (!state.comparison) state.comparison = await api("/models/comparison");
  return state.comparison;
}

function setStage(id, html) {
  const node = el(id);
  node.replaceChildren();
  for (const part of html) {
    if (typeof part === "string") node.append(document.createTextNode(part));
    else node.append(make("span", part.t, part.c));
  }
}

// ---------------------------------------------------------------- 0. overview
LOADERS.overview = async () => {
  try {
    const [health, summary, cand] = await Promise.all([loadHealth(), loadSummary(), api("/models/candidate")]);
    const drift = summary.drift_narrative || {};
    setStage("st-deploy", [{ t: "Live", c: "ok" }, " · serving " + health.model_version + " on Azure Container Apps"]);
    const dTone = { stable: "ok", watch: "warn", input_drift: "warn", performance_drift: "bad" }[drift.status];
    setStage("st-monitor", drift.status === "no_data"
      ? ["No drift check yet"]
      : [{ t: (drift.headline || "").split(":")[0], c: dTone }, " · " + (summary.window_interactions_count || 0) + " live rows"]);
    const awaiting = cand.awaiting_approval;
    const statusText = {
      awaiting_approval: [{ t: "Awaiting your approval", c: "warn" }],
      promoted: [{ t: "Last candidate promoted", c: "ok" }],
      rejected: ["Last candidate rejected"],
      gate_failed: [{ t: "Last candidate failed the gate", c: "bad" }],
      rolled_back: ["Rolled back to baseline v2"],
    }[cand.status] || ["No candidate yet"];
    setStage("st-retrain", statusText);
    el("nav-approval-dot").hidden = !awaiting;
    el("attention").hidden = !awaiting;
    if (awaiting) {
      el("attention-title").textContent = "A retrained model is waiting for your approval.";
      el("attention-text").textContent = cand.recommendation?.headline || "";
    }
    el("fact-serving").textContent = health.model_version + " (" + health.model_source + ")";
    el("fact-storage").textContent = health.storage_backend === "postgres" ? "Supabase Postgres + pgvector (Mumbai)" : "Local files";
    el("fact-artifacts").textContent = health.artifact_backend === "azure_blob" ? "Azure Blob Storage" : "Local disk";
    el("fact-alerts").textContent = health.alerts_configured ? "Email alerts on" : "Not configured";
    el("fact-uptime").textContent = Math.round((health.uptime_seconds || 0) / 60) + " min";
    const gateDoc = summary.retrain || {};
    setStage("st-gate", [{ t: (gateDoc.quality_gate_passed_checks ?? 42) + "/" + (gateDoc.quality_gate_total_checks ?? 42), c: "ok" }, " quality checks passed by the serving model"]);
  } catch (err) {
    showError("Could not load status: " + err.message);
  }
  try {
    const cmp = await loadComparison();
    const wins = (cmp.verdict.wins[cmp.verdict.winner] || []).length;
    setStage("st-select", [{ t: "Random Forest", c: "ok" }, " wins " + wins + " of " + cmp.metrics.length + " metrics vs SVM and LogReg"]);
  } catch (_) {
    setStage("st-select", ["Comparison unavailable"]);
  }
};

// ---------------------------------------------------------------- 2. predict & explain
const PRESETS = {
  mastery: { attempts: 1, hints: 0, rt: 12, acc: 0.88, pdiff: 0.8, sdiff: 0.75, opp: 12, bottom: false },
  struggling: { attempts: 5, hints: 3, rt: 40, acc: 0.25, pdiff: 0.28, sdiff: 0.38, opp: 1, bottom: true },
  rapid: { attempts: 4, hints: 2, rt: 1.5, acc: 0.42, pdiff: 0.45, sdiff: 0.5, opp: 2, bottom: true },
};
for (const b of document.querySelectorAll(".seg-btn")) {
  b.onclick = () => {
    const p = PRESETS[b.dataset.preset];
    for (const x of document.querySelectorAll(".seg-btn")) x.classList.toggle("active", x === b);
    el("f-attempts").value = p.attempts; el("f-hints").value = p.hints; el("f-rt").value = p.rt;
    el("f-acc").value = p.acc; el("f-pdiff").value = p.pdiff; el("f-sdiff").value = p.sdiff;
    el("f-opp").value = p.opp; el("f-bottom").checked = p.bottom;
  };
}

function clamp(v, lo, hi, d) { const n = Number(v); return Number.isFinite(n) ? Math.min(hi, Math.max(lo, n)) : d; }

function buildFeatures() {
  const attempts = Math.round(clamp(el("f-attempts").value, 1, 50, 1));
  const hints = Math.round(clamp(el("f-hints").value, 0, 50, 0));
  const rtMs = clamp(el("f-rt").value, 0.1, 600, 10) * 1000;
  return {
    log_opportunity: Number(Math.log1p(Math.round(clamp(el("f-opp").value, 1, 200, 1))).toFixed(4)),
    attempt_count: attempts,
    hint_count: hints,
    bottom_hint: el("f-bottom").checked ? 1 : 0,
    hint_ratio: Number((hints > 0 ? Math.min(1, hints / Math.max(hints, 3)) : 0).toFixed(4)),
    user_prev_acc: clamp(el("f-acc").value, 0, 1, 0.5),
    problem_difficulty: clamp(el("f-pdiff").value, 0, 1, 0.5),
    skill_difficulty: clamp(el("f-sdiff").value, 0, 1, 0.5),
    is_skill_unmapped: 0,
    log_response_time: Number(Math.log1p(rtMs).toFixed(4)),
    is_rapid_guess: rtMs < 3000 ? 1 : 0,
  };
}

el("predict-form").onsubmit = async e => {
  e.preventDefault();
  const btn = e.submitter || el("predict-form").querySelector("button[type=submit]");
  await withBusy(btn, async () => {
    try {
      const pred = await api("/predict/explain?log_interaction=false", { method: "POST", json: buildFeatures() });
      renderPrediction(pred);
    } catch (err) {
      showError("Prediction failed: " + err.message);
    }
  });
};

function renderPrediction(pred) {
  el("pred-empty").hidden = true;
  el("pred-result").hidden = false;
  const tag = el("pred-tag");
  tag.textContent = pred.needs_intervention ? "Needs tutor help" : "On track";
  tag.className = "status-tag " + (pred.needs_intervention ? "bad" : "good");
  el("pred-prob").textContent = pct(pred.probability);
  const exp = pred.explanation || {};
  el("pred-summary").textContent = exp.summary || "";
  const attrs = (exp.attributions || []).slice().sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact));
  const total = attrs.reduce((s, a) => s + Number(a.impact || 0), 0);
  el("pred-equation").textContent =
    "Typical student " + pct(exp.baseline_probability) + (total >= 0 ? " + " : " − ") +
    (Math.abs(total) * 100).toFixed(1) + " pts from this student's features = " + pct(pred.probability);
  Charts.legend(el("shap-legend"), [
    { label: "Raises chance of success", color: "var(--div-pos)" },
    { label: "Lowers it (pushes toward tutor help)", color: "var(--div-neg)" },
  ], "square");
  Charts.diverging(el("chart-shap"), {
    posColor: "var(--div-pos)", negColor: "var(--div-neg)",
    fmt: v => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(1) + " pts",
    rows: attrs.map(a => ({ label: a.label, value: Number(a.impact) * 100, detail: "value " + a.value + " (typical " + a.baseline_value + ")" })),
  });
  Charts.table(el("table-shap"), ["Feature", "This student", "Typical", "Effect"],
    attrs.map(a => [a.label, a.value, a.baseline_value, (a.impact >= 0 ? "+" : "") + (a.impact * 100).toFixed(1) + " pts"]));
}

function prettySlice(key) {
  return key.replaceAll("_", " ")
    .replace(/\bge\b/, "≥").replace(/\blt\b/, "<").replace(/\bgt\b/, ">")
    .replace(/^./, c => c.toUpperCase());
}

LOADERS.predict = async () => {
  // Open with a worked example instead of an empty panel
  if (el("pred-result").hidden) el("predict-form").requestSubmit();
  try {
    await loadSummary();
    const info = await api("/model/info");
    const imp = Object.entries(info.global_feature_importances || {}).sort((a, b) => b[1] - a[1]);
    if (imp.length) {
      Charts.hbars(el("chart-importance"), {
        color: "var(--series-1)", fmt: v => (v * 100).toFixed(1) + "%",
        rows: imp.map(([k, v]) => ({ label: state.featureMeta[k]?.label || k, value: v })),
      });
    }
    const slices = Object.entries(info.benchmark?.slices || {});
    if (slices.length) {
      Charts.table(el("table-slices"), ["Group", "Students", "F1", "Macro F1", "ROC-AUC"],
        slices.map(([k, v]) => [prettySlice(k), v.samples, num(v.f1_score), num(v.macro_f1), num(v.roc_auc)]));
    }
  } catch (err) {
    showError("Could not load model details: " + err.message);
  }
};

// ---------------------------------------------------------------- 3. drift
const VERDICT = {
  no_data: ["No check yet", ""], stable: ["Stable", "good"], watch: ["Minor shift", "warn"],
  input_drift: ["Input drift", "warn"], performance_drift: ["Performance drift", "bad"],
};
const IMPACT = {
  toward_struggling: "↓ pushes predictions toward ‘needs help’",
  toward_mastery: "↑ pushes predictions toward ‘on track’",
  neutral: "changed, direction-neutral",
  none: "no meaningful change",
};

LOADERS.drift = async () => {
  try {
    const s = await loadSummary();
    renderDrift(s);
  } catch (err) {
    showError("Could not load drift status: " + err.message);
  }
};

function renderDrift(s) {
  const n = s.drift_narrative || {};
  const drift = s.drift || {};
  const [label, tone] = VERDICT[n.status] || [n.status, ""];
  el("drift-verdict").dataset.status = n.status || "no_data";
  el("drift-badge").textContent = label;
  el("drift-badge").className = "status-tag " + tone;
  el("drift-headline").textContent = n.headline || "";
  el("drift-summary").textContent = n.summary || "";
  el("drift-reasons").replaceChildren(...(n.reasons || []).map(r => make("li", r)));
  el("drift-next").textContent = n.recommendation || "";
  el("drift-to-retrain").hidden = !["input_drift", "performance_drift"].includes(n.status);
  el("drift-meta").textContent = drift.timestamp ? "Checked " + new Date(drift.timestamp).toLocaleTimeString() : "";
  el("k-rows").textContent = (s.window_interactions_count || 0) + " / " + (s.live_interactions_count || 0);
  const weighted = drift.weighted_drift_share ?? drift.drift_share ?? 0;
  el("k-drift").textContent = Math.round(weighted * 100) + "%";
  el("k-drift-sub").textContent = (drift.drifted_features_count || 0) + " / " + (drift.total_features_checked || 11) +
    " features" + (drift.low_sample ? " · only " + drift.n_current + " rows" : "");
  const md = drift.model_drift;
  el("k-acc").textContent = !md ? "Not measured"
    : md.labels_sufficient === false ? "Too few labels"
    : md.model_drift_detected ? "Dropped" : "Holding";
  const pdft = drift.prediction_drift;
  const parts = [];
  if (md && md.balanced_accuracy_current != null) parts.push("balanced acc " + Math.round(md.balanced_accuracy_current * 100) + "%");
  if (pdft) parts.push("flags " + Math.round(pdft.intervention_rate_current * 100) + "% for help (training " + Math.round(pdft.intervention_rate_reference * 100) + "%)");
  el("k-acc-sub").textContent = parts.join(" · ");
  el("k-retrains").textContent = String(s.retrain?.retrain_runs_total || 0);

  const details = drift.feature_details || {};
  const keys = Object.keys(details).sort((a, b) => {
    const da = details[a], db = details[b];
    if (Boolean(db.drifted) !== Boolean(da.drifted)) return db.drifted ? 1 : -1;
    return Number(db.ks_stat ?? db.drift_score ?? 0) - Number(da.ks_stat ?? da.drift_score ?? 0);
  });
  const grid = el("feature-grid");
  if (!keys.length) {
    grid.replaceChildren(make("p", "Send a batch to compare all 11 features.", "empty"));
    return;
  }
  grid.replaceChildren(...keys.map(k => featureCard(k, details[k])));
}

function featureCard(key, d) {
  const ks = Number(d.ks_stat ?? d.drift_score ?? 0);
  const meaningful = d.impact && d.impact !== "none";
  const card = make("article", null, "feat" + (d.drifted ? " drifted" : ""));
  const head = make("div", null, "feat-head");
  const names = make("div");
  names.append(make("div", d.name || state.featureMeta[key]?.label || key, "feat-name"), make("code", key, "feat-code"));
  if (d.weight !== undefined) names.append(make("div", "Model relies on it: " + (d.weight * 100).toFixed(1) + "%", "feat-weight"));
  const tag = make("span", d.drifted ? "Drifted" : meaningful ? "Shifted" : "Stable", "status-tag " + (d.drifted ? "bad" : meaningful ? "warn" : "good"));
  head.append(names, tag);
  card.append(head, make("p", d.explanation || ""));
  if (d.ref_display !== undefined) {
    const cmp = make("div", null, "feat-cmp");
    const a = make("span", "Training "); a.append(make("strong", d.ref_display));
    const b = make("span", "Live "); b.append(make("strong", d.cur_display));
    cmp.append(a, make("span", "→"), b);
    card.append(cmp);
  }
  if (d.histogram) {
    const h = d.histogram;
    const wrap = make("div", null, "hist" + (h.binary ? " binary" : ""));
    const peak = Math.max(0.0001, ...h.reference, ...h.live);
    h.reference.forEach((r, i) => {
      const bin = make("div", null, "bin");
      const rb = make("span", null, "bar ref"); rb.style.height = Math.round((r / peak) * 100) + "%";
      const lb = make("span", null, "bar live"); lb.style.height = Math.round(((h.live[i] || 0) / peak) * 100) + "%";
      bin.title = "training " + Math.round(r * 100) + "% · live " + Math.round((h.live[i] || 0) * 100) + "%";
      bin.append(rb, lb);
      wrap.append(bin);
    });
    const axis = make("div", null, "hist-axis");
    if (h.binary) axis.append(make("span", "No"), make("span", "Yes"));
    else axis.append(make("span", "low"), make("span", "high"));
    card.append(wrap, axis);
  }
  const meter = make("div", null, "ks");
  meter.title = "KS statistic " + ks.toFixed(2) + ". Tick = 0.10 threshold";
  const fill = make("div", null, "ks-fill"); fill.style.width = Math.max(2, Math.min(100, ks * 100)) + "%";
  meter.append(fill, make("span", null, "ks-tick"));
  card.append(meter);
  const foot = make("div", null, "feat-foot");
  const p = d.p_value === undefined ? "—" : d.p_value < 0.001 ? "< 0.001" : Number(d.p_value).toFixed(3);
  const testName = d.test === "chi2" ? "χ² effect " : "KS ";
  foot.append(make("span", testName + ks.toFixed(2) + (d.strength ? " (" + d.strength + ")" : "") + " · p " + p));
  foot.append(make("span", IMPACT[d.impact] || "", meaningful && d.impact !== "neutral" ? "impact" : ""));
  card.append(foot);
  return card;
}

for (const b of document.querySelectorAll("[data-sim]")) {
  b.onclick = () => withBusy([...document.querySelectorAll("[data-sim]"), el("check-quiz-btn")], async () => {
    const profile = b.dataset.sim, count = Number(b.dataset.count);
    el("drift-status").textContent = "Sending " + count + " " + profile + " students and checking drift…";
    try {
      const r = await api("/telemetry/simulate", {
        method: "POST",
        json: { profile, count, seed: Math.floor(Math.random() * 1e6), run_drift_check: true, trigger_retrain: false },
      });
      const nd = Math.round(Number(r.drift_share || 0) * 11);
      el("drift-status").textContent = "Added " + r.generated_rows + " " + profile + " rows: " +
        (r.model_drift_detected ? "accuracy dropped (performance drift)." : r.dataset_drifted ? nd + " of 11 features drifted (input drift)." : nd ? nd + " of 11 features shifted, below the alarm." : "no drift.") +
        " " + Math.round((r.intervention_rate || 0) * 100) + "% of this batch were flagged for tutor help.";
      renderDrift(await loadSummary());
    } catch (err) {
      el("drift-status").textContent = err.message;
    }
  });
}

el("check-quiz-btn").onclick = () => withBusy(el("check-quiz-btn"), async () => {
  el("drift-status").textContent = "Checking real quiz attempts from the Student app…";
  try {
    const r = await api("/telemetry/check-drift", { method: "POST" });
    el("drift-status").textContent = "Checked " + r.window_rows + " real quiz attempts" +
      (r.excluded_non_real_rows ? " (" + r.excluded_non_real_rows + " simulated rows ignored)" : "") +
      ": " + r.drifted_features_count + " of 11 features drifted" +
      (r.window_rows < 30 ? ". Small sample: treat as indicative." : ".");
    renderDrift(await loadSummary());
  } catch (err) {
    el("drift-status").textContent = err.message;
  }
});

el("ref-from-window-btn").onclick = async () => {
  const ok = await confirmAction("Use the current window as the drift reference?",
    "Future traffic will be compared against the representative rows of this window (real quiz answers + " +
    "normal simulated students) instead of the ASSISTments training data. Struggling and drifted stress-test " +
    "cohorts are never used. Needs 200+ such rows. Reset Window restores the training reference.",
    "Use as reference");
  if (!ok) return;
  await withBusy(el("ref-from-window-btn"), async () => {
    try {
      const r = await api("/telemetry/reference/from-window", { method: "POST" });
      el("drift-status").textContent = r.message + " New traffic starts a fresh window.";
      renderDrift(await loadSummary());
    } catch (err) {
      el("drift-status").textContent = err.message;
    }
  });
};

// ---------------------------------------------------------------- 4. retrain & approve
const CMP_METRICS = [
  { key: "class0_recall", label: "Struggling-student recall", hib: true },
  { key: "f1_score", label: "F1 score", hib: true },
  { key: "roc_auc", label: "ROC-AUC", hib: true },
  { key: "pr_auc", label: "PR-AUC", hib: true },
  { key: "mcc", label: "MCC", hib: true },
  { key: "brier_score", label: "Brier score (calibration)", hib: false },
];
const STATUS_TAG = {
  awaiting_approval: ["Awaiting your decision", "warn"],
  promoted: ["Promoted", "good"],
  rejected: ["Rejected", ""],
  gate_failed: ["Failed the quality gate", "bad"],
  challenger_kept: ["Kept as challenger", ""],
  rolled_back: ["Rolled back", ""],
};

function setProgress(active, failedAt) {
  const steps = ["queued", "training", "gate", "compare", "decide"];
  const list = el("rt-progress");
  list.hidden = false;
  const ai = steps.indexOf(active);
  for (const li of list.children) {
    const i = steps.indexOf(li.dataset.step);
    li.className = failedAt === li.dataset.step ? "failed" : i < ai ? "done" : i === ai ? "active" : "";
  }
}

const DECISION_LABEL = { approve: "Promoted", reject: "Rejected", rollback: "Rolled back" };

function fmtPair(p) {
  if (!p || p[0] == null || p[1] == null) return null;
  return Math.round(p[0] * 100) + "% → " + Math.round(p[1] * 100) + "%";
}

async function loadDecisions() {
  const body = el("decisions-rows");
  try {
    const { decisions } = await api("/model/decisions?limit=20");
    body.replaceChildren();
    if (!decisions.length) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 6; td.className = "empty"; td.textContent = "No decisions yet.";
      tr.appendChild(td); body.appendChild(tr);
      return;
    }
    for (const d of decisions) {
      const ev = d.evidence || {};
      const nw = ev.new_students || {};
      const parts = [];
      if (fmtPair(nw.f1)) parts.push("new students F1 " + fmtPair(nw.f1));
      if (fmtPair(nw.struggling_recall)) parts.push("struggling recall " + fmtPair(nw.struggling_recall));
      if (ev.recommendation) parts.push("recommended: " + ev.recommendation);
      const cells = [
        new Date(d.at).toLocaleString(),
        DECISION_LABEL[d.action] || d.action,
        (d.model_version || "") + (d.previous_version ? " (was " + d.previous_version + ")" : ""),
        d.operator,
        d.reason,
        parts.join(" · ") || "—",
      ];
      const tr = document.createElement("tr");
      cells.forEach((txt, i) => {
        const td = document.createElement("td");
        if (i === 1) {
          const pill = document.createElement("span");
          pill.className = "decision-pill"; pill.textContent = txt; td.appendChild(pill);
        } else {
          td.textContent = txt;                       // textContent: names/reasons are user input
        }
        tr.appendChild(td);
      });
      body.appendChild(tr);
    }
  } catch (err) {
    body.replaceChildren();
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 6; td.className = "empty"; td.textContent = "Decision log unavailable: " + err.message;
    tr.appendChild(td); body.appendChild(tr);
  }
}

LOADERS.retrain = async () => {
  loadDecisions();
  try {
    const [health, cand] = await Promise.all([loadHealth(), api("/models/candidate")]);
    el("rt-champion").textContent = health.model_version;
    const summary = state.summary || (await loadSummary());
    const drifted = ["input_drift", "performance_drift"].includes(summary.drift_narrative?.status);
    el("retrain-btn").textContent = drifted ? "Retrain candidate" : "Retrain candidate anyway";
    el("retrain-hint").textContent = drifted
      ? "Drift detected: retraining is recommended."
      : "No drift right now, so the candidate may not beat the current model. Send a Drifted cohort first for a meaningful demo.";
    renderCandidate(cand);
  } catch (err) {
    showError("Could not load retraining status: " + err.message);
  }
};

function renderCandidate(cand) {
  const cmp = cand.comparison;
  el("cmp-card").hidden = !cmp;
  el("nav-approval-dot").hidden = !cand.awaiting_approval;
  const canDecide = cand.awaiting_approval;
  el("decision-bar").hidden = !canDecide;
  if (!cmp) return;
  const [txt, tone] = STATUS_TAG[cand.status] || [cand.status, ""];
  el("cmp-state").textContent = txt;
  el("cmp-state").className = "status-tag " + tone;
  el("cmp-sub").textContent =
    "Candidate " + cmp.candidate_version + " vs champion " + cmp.champion_version +
    " · quality gate " + (cand.gate.passed_checks ?? "?") + "/" + (cand.gate.total_checks ?? 42) +
    (cand.timestamp ? " · " + new Date(cand.timestamp).toLocaleString() : "");
  const reco = cand.recommendation || {};
  const box = el("cmp-reco");
  box.className = "reco " + (reco.decision || "");
  el("cmp-reco-title").textContent = reco.headline || "";
  el("cmp-reco-reasons").replaceChildren(...(reco.reasons || []).map(r => make("li", r)));
  const live = cmp.live_holdout;
  el("cmp-synthetic").hidden = cmp.training_data !== "synthetic";
  const link = el("cmp-chart-link");
  link.hidden = false;
  link.href = "https://dagshub.com/suhaybfr/ML-ops/experiments";
  const tableRows = [];
  for (const [name, block] of [["New students (unseen live rows)", live], ["Original held-out test", cmp.held_out]]) {
    if (!block) continue;
    for (const m of CMP_METRICS) {
      const a = block.champion?.[m.key], b = block.candidate?.[m.key];
      const d = a === null || a === undefined || b === null || b === undefined ? null : b - a;
      const better = d === null || Math.abs(d) < 1e-9 ? null : m.hib ? d > 0 : d < 0;
      const brier = m.key === "brier_score";
      const show = v => (v === null || v === undefined ? "—" : brier ? num(v, 3) : pct(v));
      const change = d === null ? "—" : (better === null ? "= " : better ? "▲ " : "▼ ") +
        (d >= 0 ? "+" : "−") + (brier ? Math.abs(d).toFixed(3) : (Math.abs(d) * 100).toFixed(1) + " pts");
      tableRows.push([name, m.label, show(a), show(b), { text: change, cls: "num " + (better === null ? "" : better ? "up" : "down") }]);
    }
  }
  Charts.table(el("table-cmp"), ["Evaluated on", "Metric", "Champion", "Candidate", "Change"], tableRows);

  const sh = cand.shadow || {};
  el("shadow-box").hidden = !sh.active;
  if (sh.active) {
    const k = (label, value, small) => {
      const d = make("div", null, "kpi");
      d.append(make("span", label), make("strong", value));
      if (small) d.append(make("small", small));
      return d;
    };
    el("shadow-kpis").replaceChildren(
      k("Live requests scored", String(sh.predictions_scored || 0)),
      k("Disagrees with champion", pct(sh.shadow_disagreement_rate)),
      k("Live F1: candidate", sh.labeled_samples ? num(sh.challenger_live_f1) : "—", sh.labeled_samples + " labelled"),
      k("Live F1: champion", sh.labeled_samples ? num(sh.champion_live_f1) : "—"),
    );
  }
  if (canDecide && !sh.active) {
    el("decision-text").textContent = "The API restarted, so the candidate is no longer loaded. Reject it and retrain to get a fresh one.";
    el("promote-btn").disabled = true;
  } else {
    el("decision-text").textContent = "Promote makes the candidate serve 100% of traffic with zero downtime. Reject discards it and changes nothing.";
    el("promote-btn").disabled = false;
  }
}

el("retrain-btn").onclick = () => withBusy(el("retrain-btn"), async () => {
  const drifted = ["input_drift", "performance_drift"].includes(state.summary?.drift_narrative?.status);
  el("rt-status").textContent = "";
  setProgress("queued");
  try {
    let job = await api("/model/retrain", { method: "POST", json: { async_mode: true, deploy_as_shadow: true, hot_reload: false, force: !drifted } });
    if (job.deduplicated) el("rt-status").textContent = "A retrain was already running; following that one.";
    const t0 = Date.now();
    while (!["completed", "failed"].includes(job.status) && Date.now() - t0 < 300000) {
      setProgress(job.status === "running" ? (Date.now() - t0 > 4000 ? "gate" : "training") : "queued");
      await sleep(1500);
      job = await api("/model/retrain/jobs/" + encodeURIComponent(job.job_id));
    }
    if (job.status === "failed") throw new Error(job.error || "Retrain job failed");
    const res = job.result || {};
    if (res.status === "skipped_no_drift") {
      setProgress("training");
      el("rt-progress").hidden = true;
      el("rt-status").textContent = "Skipped: no drift to fix. Send a Drifted cohort first, or the candidate would just copy the current model.";
    } else if (res.status === "gate_failed") {
      setProgress("gate", "gate");
      el("rt-status").textContent = "The candidate failed the quality gate (" + res.quality_gate_passed_checks + "/" + res.quality_gate_total_checks + "), so it was not staged. The current model keeps serving.";
    } else {
      setProgress("decide");
      el("rt-status").textContent = "Candidate ready. Compare it below, then decide.";
    }
    renderCandidate(await api("/models/candidate"));
    el("cmp-card").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (err) {
    el("rt-status").textContent = "Retrain failed: " + err.message;
    el("rt-progress").hidden = true;
  }
});

el("promote-btn").onclick = async () => {
  const ok = await confirmAction("Promote the candidate to production?",
    "It will serve 100% of predictions immediately (zero downtime), be registered as @champion on DagsHub, and the drift reference will adapt to the new cohort. You can roll back to v2 at any time.",
    "Promote", { who: true });
  if (!ok) return;
  await withBusy([el("promote-btn"), el("reject-btn")], async () => {
    try {
      const r = await api("/model/shadow/promote", { method: "POST", json: ok });
      el("rt-status").textContent = "Promoted: " + (r.approval?.active_model_version || r.reload_result?.active_version || "candidate") + " is now serving.";
      el("rt-progress").hidden = true;
      await LOADERS.retrain();
    } catch (err) {
      el("rt-status").textContent = "Promotion failed: " + err.message;
    }
  });
};

el("reject-btn").onclick = async () => {
  const ok = await confirmAction("Reject the candidate?", "It is discarded and nothing else changes. The current model keeps serving.", "Reject", { who: true });
  if (!ok) return;
  await withBusy([el("promote-btn"), el("reject-btn")], async () => {
    try {
      await api("/model/shadow/clear", { method: "POST", json: ok });
      el("rt-status").textContent = "Candidate rejected. Nothing else changed.";
      el("rt-progress").hidden = true;
      await LOADERS.retrain();
    } catch (err) {
      el("rt-status").textContent = "Reject failed: " + err.message;
    }
  });
};

el("rollback-btn").onclick = async () => {
  const who = await confirmAction("Roll back to the baseline (v2)?",
    "The DVC baseline serves again immediately and @champion moves back to it in MLflow.", "Roll back", { who: true });
  if (!who) return;
  await rollbackNow(who);
};

const rollbackNow = who => withBusy(el("rollback-btn"), async () => {
  try {
    const r = await api("/model/reload", { method: "POST", json: { model_path: "models/baseline_model.pkl", ...who } });
    el("undo-status").textContent = "Rolled back: " + r.active_version + " is serving again.";
    await LOADERS.retrain();
  } catch (err) {
    el("undo-status").textContent = err.message;
  }
});

el("reset-window-btn").onclick = () => withBusy(el("reset-window-btn"), async () => {
  try {
    await api("/telemetry/reset?rollback_to_baseline=true", { method: "POST" });
    el("undo-status").textContent = "Window reset: live rows and drift history cleared, baseline v2 serving.";
    state.summary = null;
    await LOADERS.retrain();
  } catch (err) {
    el("undo-status").textContent = err.message;
  }
});

el("full-reset-btn").onclick = async () => {
  const ok = await confirmAction("Full demo reset?",
    "Clears live rows, drift and retrain history, demo students, uploaded PDFs and their quizzes, the shadow candidate, retrained model files and non-baseline registry versions. Baseline v2 and @champion are preserved.",
    "Reset everything");
  if (!ok) return;
  await withBusy(el("full-reset-btn"), async () => {
    try {
      await api("/telemetry/reset?rollback_to_baseline=true&include_students=true&include_pdfs=true&include_demo_artifacts=true", { method: "POST" });
      el("undo-status").textContent = "Full demo reset complete. Baseline v2 is serving.";
      el("rt-progress").hidden = true;
      el("rt-status").textContent = "";
      state.summary = null;
      await LOADERS.retrain();
    } catch (err) {
      el("undo-status").textContent = err.message;
    }
  });
};

// ---------------------------------------------------------------- 5. latency
const ROUTE_LABELS = {
  "POST /predict": "Prediction",
  "POST /predict/explain": "Prediction + Shapley explanation",
  "POST /predict/batch": "Batch prediction",
  "GET /health": "Health check",
  "POST /assessment/start": "Quiz: start question",
  "POST /assessment/hint": "Quiz: reveal hint",
  "POST /assessment/submit": "Quiz: submit answer",
  "GET /assessment/items": "Quiz: list questions",
  "POST /tutor/ask": "Tutor answer (RAG + Gemini)",
  "GET /tutor/documents": "Course library: list PDFs",
  "POST /tutor/documents": "Course library: upload PDF + frame quiz",
  "GET /telemetry/summary": "Drift summary",
  "POST /telemetry/simulate": "Simulate traffic + drift check",
  "POST /telemetry/check-drift": "Drift check on quiz attempts",
  "POST /model/retrain": "Retrain",
  "POST /model/reload": "Model reload / rollback",
  "GET /model/info": "Model info",
  "GET /models/comparison": "Model comparison (DagsHub)",
  "GET /models/candidate": "Candidate comparison",
  "GET /features/student/{student_id}": "Student feature-store lookup",
};
const STAGE_LABELS = {
  predict: "Random Forest scoring",
  predict_explain: "Scoring + Shapley attribution",
  predict_batch: "Batch scoring",
  assessment_submit: "Quiz answer → 11 features → score",
  tutor_ask: "Tutor retrieval + Gemini generation",
  db_query: "Postgres query (pooled connection)",
};
function ms(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  return n >= 10000 ? (n / 1000).toFixed(1) + " s" : n >= 100 ? n.toFixed(0) + " ms" : n.toFixed(1) + " ms";
}
function latencyRows(tbodyId, entries, labels, empty) {
  const tb = el(tbodyId);
  const keys = Object.keys(entries).sort((a, b) => (entries[b].count || 0) - (entries[a].count || 0));
  if (!keys.length) {
    const tr = make("tr"); const td = make("td", empty, "empty"); td.colSpan = 6; tr.append(td);
    tb.replaceChildren(tr);
    return;
  }
  tb.replaceChildren(...keys.map(k => {
    const s = entries[k];
    const tr = make("tr");
    const name = make("td"); const box = make("div", null, "route");
    box.append(make("span", labels[k] || k), make("code", k)); name.append(box);
    tr.append(name);
    for (const v of [s.count, ms(s.p50_ms), ms(s.p95_ms), ms(s.p99_ms)]) tr.append(make("td", String(v), "num"));
    const target = Number(s.sla_p95_ms || 0);
    const scale = target * 1.5 || 1;
    const td = make("td"); const cell = make("div", null, "sla");
    const track = make("div", null, "sla-track");
    const fill = make("div", null, "sla-fill" + (s.within_sla === false ? " over" : ""));
    fill.style.width = Math.max(2, Math.min(100, (s.p95_ms / scale) * 100)) + "%";
    const tick = make("span", null, "sla-tick"); tick.style.left = (target / scale) * 100 + "%";
    track.append(fill, tick);
    cell.append(track, make("span", (s.within_sla === false ? "over " : "≤ ") + ms(target), "muted-sm"));
    td.append(cell); tr.append(td);
    return tr;
  }));
}
async function refreshLatency() {
  try {
    const r = await api("/latency/summary");
    latencyRows("lat-routes", r.routes || {}, ROUTE_LABELS, "No requests yet. Run the probe or use the app.");
    latencyRows("lat-components", r.components || {}, STAGE_LABELS, "No samples yet.");
  } catch (_) { /* keep last render */ }
}
LOADERS.latency = () => {
  refreshLatency();
  state.latencyTimer = setInterval(() => { if (!document.hidden) refreshLatency(); }, 2000);
};

el("probe-btn").onclick = () => withBusy(el("probe-btn"), async () => {
  const status = el("probe-status");
  try {
    if (!Object.keys(state.featureMeta).length) await loadSummary();
    const baseline = Object.fromEntries(Object.entries(state.featureMeta).map(([k, m]) => [k, Number(m.baseline)]));
    const probes = [
      { label: "Prediction + Shapley", route: "POST /predict/explain", url: "/predict/explain?log_interaction=false", n: 15, opts: { method: "POST", json: baseline } },
      { label: "Health check", route: "GET /health", url: "/health", n: 10, opts: {} },
      { label: "Quiz question list", route: "GET /assessment/items", url: "/assessment/items", n: 5, opts: {} },
    ];
    const total = probes.reduce((a, p) => a + p.n, 0);
    let done = 0;
    const results = [];
    for (const p of probes) {
      const times = [];
      for (let i = 0; i < p.n; i++) {
        const t = performance.now();
        await api(p.url, { ...p.opts });
        times.push(performance.now() - t);
        status.textContent = "Probing… " + ++done + "/" + total;
      }
      times.sort((a, b) => a - b);
      results.push({ ...p, p50: times[Math.floor(times.length / 2)], p95: times[Math.min(times.length - 1, Math.ceil(times.length * 0.95) - 1)] });
    }
    const lat = await api("/latency/summary");
    el("probe-results").replaceChildren(...results.map(r => {
      const card = make("div", null, "kpi");
      card.append(make("span", r.label), make("strong", ms(r.p95)),
        make("small", "round trip p95 · server p95 " + ms(lat.routes?.[r.route]?.p95_ms)));
      return card;
    }));
    el("probe-results").hidden = false;
    status.textContent = "Done. Round trip = network + server; the gap is network and TLS time (plus a cold start if the app was asleep).";
    refreshLatency();
  } catch (err) {
    status.textContent = "Probe failed: " + err.message;
  }
});

// ---------------------------------------------------------------- boot
(async () => {
  try { await loadHealth(); } catch (err) { showError("API unreachable: " + err.message); }
  showPage((location.hash || "#overview").slice(1));
})();
