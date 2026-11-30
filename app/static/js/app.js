const pendingSaveKeys = new Map(); // Page-memory only; retained on uncertain saves.
let historyAccessKey = "";

/**
 * Client application for the heart-disease classification research demo.
 * Coordinates UI tabs, prediction requests, SHAP visualizations, history, and analytics.
 */

document.addEventListener("DOMContentLoaded", () => {
  loadActiveModel();
  initTabs();
  initForm();
  initHistoryTab();
  initAnalyticsTab();
});

// ================= Tab Management =================
function initTabs() {
  const tabButtons = document.querySelectorAll(".tab-btn");
  const tabPanels = document.querySelectorAll(".tab-panel");

  tabButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetId = btn.getAttribute("data-tab");

      tabButtons.forEach((b) => b.classList.remove("active"));
      tabPanels.forEach((p) => p.classList.remove("active"));

      btn.classList.add("active");
      document.getElementById(targetId).classList.add("active");

      if (targetId === "history-tab") {
        loadHistory();
      } else if (targetId === "analytics-tab") {
        loadAnalytics();
      }
    });
  });
}

// ================= Prediction Form =================
function initForm() {
  const form = document.getElementById("patient-form");
  const btnLowRisk = document.getElementById("btn-load-low-risk");
  const btnHighRisk = document.getElementById("btn-load-high-risk");

  // Illustrative example A; no clinical category is assigned to a preset.
  btnLowRisk.addEventListener("click", () => {
    fillFormValues({
      age: 36,
      sex: 0,
      cp: 1,
      trestbps: 115,
      chol: 175,
      fbs: 0,
      restecg: 0,
      thalach: 178,
      exang: 0,
      oldpeak: 0.0,
      slope: 1,
      ca: 0,
      thal: 3,
    });
  });

  // Illustrative example B.
  btnHighRisk.addEventListener("click", () => {
    fillFormValues({
      age: 67,
      sex: 1,
      cp: 4,
      trestbps: 160,
      chol: 286,
      fbs: 1,
      restecg: 2,
      thalach: 108,
      exang: 1,
      oldpeak: 3.2,
      slope: 3,
      ca: 2,
      thal: 7,
    });
  });

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    await submitPrediction();
  });
}

function fillFormValues(data) {
  for (const [key, value] of Object.entries(data)) {
    const input = document.getElementById(key);
    if (input) {
      input.value = value;
    }
  }
}

async function submitPrediction() {
  const submitBtn = document.getElementById("btn-submit-prediction");
  submitBtn.disabled = true;
  submitBtn.textContent = "Classifying record and computing explanation…";

  const payload = {
    input_schema_version: "uci-heart-v1",
    age: parseInt(document.getElementById("age").value),
    sex: parseInt(document.getElementById("sex").value),
    cp: parseInt(document.getElementById("cp").value),
    trestbps: parseFloat(document.getElementById("trestbps").value),
    chol: parseFloat(document.getElementById("chol").value),
    fbs: parseInt(document.getElementById("fbs").value),
    restecg: parseInt(document.getElementById("restecg").value),
    thalach: parseFloat(document.getElementById("thalach").value),
    exang: parseInt(document.getElementById("exang").value),
    oldpeak: parseFloat(document.getElementById("oldpeak").value),
    slope: parseInt(document.getElementById("slope").value),
    ca: parseInt(document.getElementById("ca").value),
    thal: parseInt(document.getElementById("thal").value),
  };

  const errorBox = document.getElementById("prediction-error");
  errorBox.hidden = true;
  document.getElementById("prediction-result-card").style.display = "none";
  const save = document.getElementById("save-prediction")?.checked ?? false;
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 60000);
  try {
    if (save && !historyAccessKey) throw new Error("Unlock private history before saving.");
    const fingerprint = JSON.stringify(payload);
    if (save && !pendingSaveKeys.has(fingerprint)) pendingSaveKeys.set(fingerprint, Array.from(crypto.getRandomValues(new Uint8Array(16)), b => b.toString(16).padStart(2, "0")).join(""));
    const response = await fetch(save ? "/api/v1/predict?persist=true" : "/api/v1/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...(save ? { ...historyHeaders(), "Idempotency-Key": pendingSaveKeys.get(fingerprint) } : {}) },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });

    if (!response.ok) {
      if (response.status === 401 || response.status === 403) lockHistory();
      const err = await response.json();
      throw new Error(Array.isArray(err.detail) ? err.detail.map(e => `${e.loc.at(-1)}: ${e.msg}`).join("; ") : err.detail || "Prediction request failed.");
    }

    const data = await response.json();
    if (save) pendingSaveKeys.delete(fingerprint);
    renderPredictionResult(data);
  } catch (error) {
    errorBox.textContent = error.name === "AbortError"
      ? "The request timed out. " + (save ? "Saving may have completed; check history before submitting again." : "Please retry later.")
      : `Prediction could not be completed. ${error.message}` + (save ? " Check history before submitting again; saving may have completed." : "");
    errorBox.hidden = false;
  } finally {
    clearTimeout(timeout);
    submitBtn.disabled = false;
    submitBtn.textContent = "Classify Record";
  }
}

function renderPredictionResult(data) {
  const resultCard = document.getElementById("prediction-result-card");
  resultCard.style.display = "block";

  // Display the uncalibrated model output on a 0–100 score scale.
  const probPercent = (data.model_score ?? data.probability) * 100;
  document.getElementById("result-percentage").textContent = probPercent.toFixed(1);

  // Update SVG radial gauge
  const progressCircle = document.getElementById("gauge-progress-bar");
  const circumference = 2 * Math.PI * 65; // radius = 65
  const offset = circumference - (probPercent / 100) * circumference;
  progressCircle.style.strokeDashoffset = offset;

  // Display-only bands; support legacy-named values from older responses.
  const riskBadge = document.getElementById("result-risk-badge");
  riskBadge.className = "risk-badge";
  progressCircle.classList.remove("risk-low", "risk-moderate", "risk-high");

  const band = data.score_band ?? data.risk_tier;
  if (band === "low" || band === "Low Risk") {
    riskBadge.classList.add("risk-low");
    progressCircle.classList.add("risk-low");

  } else if (band === "middle" || band === "Moderate Risk") {
    riskBadge.classList.add("risk-moderate");
    progressCircle.classList.add("risk-moderate");

  } else if (band === "high" || band === "High Risk") {
    riskBadge.classList.add("risk-high");
    progressCircle.classList.add("risk-high");

  }

  riskBadge.textContent = data.score_band_label ?? scoreBandLabel(band);

  // Model details
  document.getElementById("result-model-name").textContent = `${data.model_name} (${data.model_version})`;

  document.getElementById("prediction-class").textContent = data.prediction_label ?? classificationLabel(data);
  document.getElementById("explanation-context").textContent = data.explanation_status === "available"
    ? `${data.explanation_method} on the model-output scale; training reference ${formatModelScore(data.explanation_base_value)}. Contributions are model associations.`
    : "SHAP explanation is unavailable for this prediction. The model score is still shown.";
  // Render local SHAP attributions
  renderLocalShapAttributions(data.feature_attributions);

  // Scroll smoothly to results
  resultCard.scrollIntoView({ behavior: "smooth" });
}

function renderLocalShapAttributions(attributions) {
  const container = document.getElementById("shap-attributions-list");
  container.innerHTML = "";

  if (!attributions || attributions.length === 0) {
    container.innerHTML = "<p style='color: var(--text-muted);'>No feature attributions available.</p>";
    return;
  }

  const maxImpact = Math.max(...attributions.map(a => a.abs_attribution), 1e-12);
  attributions.forEach((attr) => {
    const item = document.createElement("div");
    item.className = "attribution-item";

    const raisesScore = (attr.score_direction ?? (attr.attribution > 0 ? "increases_score" : "decreases_score")) === "increases_score";
    const barWidth = Math.min(Math.round(attr.abs_attribution / maxImpact * 100), 100);

    const friendlyName = getFeatureDisplayName(attr.base_feature);
    const impact = `${attr.attribution > 0 ? "+" : ""}${(attr.attribution * 100).toFixed(2)} score pts`;

    item.innerHTML = `
      <div class="attr-info">
        <span class="attr-name">${friendlyName}</span>
        <span class="attr-val">Patient value: <strong>${attr.patient_value ?? "N/A"}</strong></span>
      </div>
      <div class="attr-impact-bar">
        <span style="font-size:0.75rem; color:${raisesScore ? 'var(--danger)' : 'var(--success)'}; font-weight:600;">
          ${impact}
        </span>
        <div class="bar-pill ${raisesScore ? 'raises-score' : 'lowers-score'}" style="width: ${barWidth}px;"></div>
      </div>
    `;
    container.appendChild(item);
  });
}

function getFeatureDisplayName(name) {
  const dict = {
    age: "Age",
    sex: "Biological Sex",
    cp: "Chest Pain Type",
    trestbps: "Resting Blood Pressure",
    chol: "Serum Cholesterol",
    fbs: "Fasting Blood Sugar",
    restecg: "Resting ECG",
    thalach: "Max Heart Rate",
    exang: "Exercise Angina",
    oldpeak: "ST Depression",
    slope: "ST Slope",
    ca: "Fluoroscopy Vessels",
    thal: "Thallium Stress Test",
  };
  return dict[name] || name;
}

// ================= History Tab =================
function historyHeaders() {
  return { Authorization: `Bearer ${historyAccessKey}` };
}

function historyError(message) {
  const error = document.getElementById("history-error");
  error.textContent = message;
  error.hidden = false;
}

function lockHistory() {
  historyAccessKey = "";
  document.getElementById("history-private").hidden = true;
  document.getElementById("history-table-body").replaceChildren();
  for (const id of ["stat-total-count", "stat-low-risk", "stat-high-risk"]) document.getElementById(id).textContent = "0";
  document.getElementById("stat-avg-risk").textContent = "0.0 / 100";
  const form = document.getElementById("history-unlock-form");
  if (form) {
    form.hidden = false;
    document.getElementById("history-access-key").value = "";
    document.getElementById("history-lock").hidden = true;
    document.getElementById("history-status").textContent = "Private history is locked. An operator access key is required.";
  }
  const save = document.getElementById("save-prediction");
  if (save) { save.checked = false; save.disabled = true; }
}

function initHistoryTab() {
  document.getElementById("history-risk-filter").addEventListener("change", loadHistory);
  document.getElementById("btn-refresh-history").addEventListener("click", loadHistory);
  document.getElementById("history-lock")?.addEventListener("click", lockHistory);
  document.getElementById("history-export").addEventListener("click", exportHistory);
  document.getElementById("history-unlock-form")?.addEventListener("submit", async (event) => {
    event.preventDefault();
    const input = document.getElementById("history-access-key");
    historyAccessKey = input.value.trim();
    input.value = "";
    const button = document.getElementById("history-unlock");
    button.disabled = true;
    try { await loadHistory(); }
    finally { button.disabled = false; }
  });
  window.addEventListener("pagehide", lockHistory);
}

async function loadHistory() {
  if (!historyAccessKey || document.getElementById("history-tab").dataset.enabled !== "true") return;
  const key = historyAccessKey;
  const filter = document.getElementById("history-risk-filter").value;
  let url = "/api/v1/history?limit=100";
  if (filter) url += `&score_band=${encodeURIComponent(filter)}`;
  try {
    const responses = await Promise.all([fetch(url, { headers: historyHeaders(), cache: "no-store" }),
      fetch("/api/v1/history/stats", { headers: historyHeaders(), cache: "no-store" })]);
    if (key !== historyAccessKey) return;
    if (responses.some(r => !r.ok)) {
      const denied = responses.some(r => [401,403].includes(r.status));
      lockHistory();
      historyError(denied ? "History could not be unlocked. Check the access key and try again." : "History could not be loaded. Unlock to retry.");
      return;
    }
    const [histData, statsData] = await Promise.all(responses.map(r => r.json()));
    if (key !== historyAccessKey) return;
    document.getElementById("history-error").hidden = true;
    document.getElementById("history-private").hidden = false;
    document.getElementById("history-unlock-form").hidden = true;
    document.getElementById("history-lock").hidden = false;
    document.getElementById("history-status").textContent = "Private history is unlocked for this page. Lock or reload to clear access.";
    document.getElementById("save-prediction").disabled = false;
    renderHistoryStats(statsData);
    renderHistoryTable(histData.items);
  } catch (_) {
    if (key !== historyAccessKey) return;
    lockHistory();
    historyError("History could not be loaded. Check the connection and unlock to retry.");
  }
}

async function exportHistory(event) {
  event.preventDefault();
  if (!historyAccessKey) { historyError("Unlock private history before exporting."); return; }
  const key = historyAccessKey;
  try {
    const response = await fetch("/api/v1/history/export/csv", { headers: historyHeaders(), cache: "no-store" });
    if (key !== historyAccessKey) return;
    if (!response.ok) { if ([401,403].includes(response.status)) lockHistory(); throw new Error(); }
    const blob = await response.blob();
    if (key !== historyAccessKey) return;
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url; link.download = "heart_disease_classifications.csv";
    document.body.appendChild(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (_) { historyError("Export could not be completed. Unlock history and retry."); }
}

function renderHistoryStats(stats) {
  document.getElementById("stat-total-count").textContent = stats.total_assessments;
  document.getElementById("stat-low-risk").textContent = stats.low_score_count ?? stats.low_risk_count;
  document.getElementById("stat-high-risk").textContent = stats.high_score_count ?? stats.high_risk_count;
  document.getElementById("stat-avg-risk").textContent = formatModelScore(stats.mean_model_score ?? stats.average_predicted_risk);
}

function renderHistoryTable(records) {
  const tbody = document.getElementById("history-table-body");
  tbody.innerHTML = "";

  if (records.length === 0) {
    tbody.innerHTML = `<tr><td colspan="9" style="text-align:center; color:var(--text-muted); padding:2rem;">No stored classification records found.</td></tr>`;
    return;
  }

  records.forEach((r) => {
    const tr = document.createElement("tr");
    const d = new Date(r.created_at);
    const dateFormatted = d.toLocaleDateString() + " " + d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

    const band = r.score_band ?? r.risk_tier;
    const badgeClass = ["low", "Low Risk"].includes(band) ? "risk-low" : ["middle", "Moderate Risk"].includes(band) ? "risk-moderate" : ["high", "High Risk"].includes(band) ? "risk-high" : "";

    const values = [`#${r.id}`, dateFormatted,
      `${r.patient_data.age} y/o (${r.patient_data.sex === 1 ? 'M' : 'F'})`,
      `${r.patient_data.trestbps} mm Hg / ${r.patient_data.chol} mg/dl`,
      classificationLabel(r), formatModelScore(r.model_score ?? r.probability),
      scoreBandLabel(band), `${r.model_version} / ${r.input_schema_version}`];
    values.forEach((value, index) => {
      const td = document.createElement("td");
      td.textContent = value;
      if (index === 6) { const badge = document.createElement("span"); badge.className = `risk-badge ${badgeClass}`; badge.textContent = value; td.replaceChildren(badge); }
      tr.appendChild(td);
    });
    const actions = document.createElement("td");
    const remove = document.createElement("button");
    remove.type = "button"; remove.className = "btn-danger-sm"; remove.textContent = "Delete";
    remove.addEventListener("click", () => deleteRecord(r.id));
    actions.appendChild(remove); tr.appendChild(actions);
    tbody.appendChild(tr);
  });
}

async function deleteRecord(id) {
  if (!historyAccessKey || !confirm(`Delete stored record #${id}? This cannot be undone.`)) return;
  const key = historyAccessKey;
  try {
    const response = await fetch(`/api/v1/history/${encodeURIComponent(id)}`, { method: "DELETE", headers: historyHeaders() });
    if (key !== historyAccessKey) return;
    if (!response.ok) { if ([401,403].includes(response.status)) lockHistory(); throw new Error(); }
    await loadHistory();
  } catch (_) { historyError("Delete could not be completed. Unlock history and retry."); }
}

// ================= Analytics Tab =================
function initAnalyticsTab() {}

async function loadAnalytics() {
  try {
    const [info, comparison, importance, curves, validation] = await Promise.all([
      fetchJSON("/api/v1/analytics/model-info"),
      fetchJSON("/api/v1/analytics/model-comparison"),
      fetchJSON("/api/v1/analytics/global-importance"),
      fetchJSON("/api/v1/analytics/curves"),
      fetchJSON("/api/v1/analytics/validation-summary"),
    ]);

    document.getElementById("analytics-error").hidden = true;
    document.getElementById("analytics-protocol").textContent = `${info.model_name}: ${info.training_samples} training / ${info.test_samples} previously evaluated source holdout records. These are historical disease-label classification results; CV values are selection statistics.`;
    document.getElementById("importance-context").textContent = `${info.explanation_method} on the model-output scale across ${info.global_explanation_sample_size} training records; associations are not causal effects.`;
    renderValidation(validation);

    renderModelComparisonTable(comparison, info.model_name);
    renderTestMetricsCard(info);
    renderGlobalImportanceChart(importance);
    renderRocCurve(curves.roc_curve);
  } catch (err) {
    const box = document.getElementById("analytics-error");
    box.textContent = "Research results could not be loaded. Please reopen this tab to retry.";
    box.hidden = false;
  }
}

function renderModelComparisonTable(comp, activeModel) {
  const tbody = document.getElementById("comparison-table-body");
  tbody.innerHTML = "";

  for (const [modelName, m] of Object.entries(comp).sort((a, b) => b[1].cv_roc_auc_mean - a[1].cv_roc_auc_mean)) {
    const tr = document.createElement("tr");
    const isSelected = modelName === activeModel;

    tr.innerHTML = `
      <td>
        <strong>${modelName}</strong>
        ${isSelected ? '<span class="badge-best">Selected Pipeline</span>' : ''}
      </td>
      <td>${(m.cv_accuracy_mean * 100).toFixed(1)}% ± ${(m.cv_accuracy_std * 100).toFixed(1)}%</td>
      <td>${(m.cv_precision_mean * 100).toFixed(1)}%</td>
      <td>${(m.cv_recall_mean * 100).toFixed(1)}%</td>
      <td>${(m.cv_f1_mean * 100).toFixed(1)}%</td>
      <td><strong>${m.cv_roc_auc_mean.toFixed(4)}</strong> ± ${m.cv_roc_auc_std.toFixed(4)}</td>
    `;
    tbody.appendChild(tr);
  }
}

function renderTestMetricsCard(info) {
  const m = info.test_metrics;
  if (!m) return;

  document.getElementById("test-accuracy").textContent = `${(m.accuracy * 100).toFixed(1)}%`;
  document.getElementById("test-recall").textContent = `${(m.recall * 100).toFixed(1)}%`;
  document.getElementById("test-specificity").textContent = `${(m.specificity * 100).toFixed(1)}%`;
  document.getElementById("test-roc-auc").textContent = m.roc_auc.toFixed(4);
}

function renderGlobalImportanceChart(importanceList) {
  const container = document.getElementById("global-importance-container");
  container.innerHTML = "";

  if (!importanceList || importanceList.length === 0) return;

  const maxVal = Math.max(...importanceList.map((x) => x.importance));

  importanceList.slice(0, 10).forEach((item) => {
    const row = document.createElement("div");
    row.style.display = "flex";
    row.style.alignItems = "center";
    row.style.margin = "0.4rem 0";
    row.style.fontSize = "0.85rem";

    const widthPercent = (item.importance / maxVal) * 100;
    const displayName = getFeatureDisplayName(item.feature);

    row.innerHTML = `
      <div style="width: 140px; font-weight: 600; color: var(--secondary); text-overflow: ellipsis; overflow: hidden; white-space: nowrap;">
        ${displayName}
      </div>
      <div style="flex: 1; background: #e2e8f0; height: 14px; border-radius: 4px; overflow: hidden; margin: 0 0.75rem;">
        <div style="width: ${widthPercent}%; background: var(--primary); height: 100%; border-radius: 4px;"></div>
      </div>
      <div style="width: 45px; text-align: right; font-weight: 700; color: var(--text-muted);">
        ${item.importance.toFixed(3)}
      </div>
    `;
    container.appendChild(row);
  });
}

function renderRocCurve(rocData) {
  const canvas = document.getElementById("roc-canvas");
  if (!canvas || !rocData || !rocData.fpr) return;

  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  const padding = 35;

  ctx.clearRect(0, 0, w, h);

  // Background grid
  ctx.strokeStyle = "#e2e8f0";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let i = 0; i <= 4; i++) {
    const x = padding + (i / 4) * (w - 2 * padding);
    const y = h - padding - (i / 4) * (h - 2 * padding);
    // Vertical grid
    ctx.moveTo(x, padding);
    ctx.lineTo(x, h - padding);
    // Horizontal grid
    ctx.moveTo(padding, y);
    ctx.lineTo(w - padding, y);

    // Labels
    ctx.fillStyle = "#64748b";
    ctx.font = "10px sans-serif";
    ctx.fillText((i / 4).toFixed(2), x - 10, h - padding + 15);
    ctx.fillText((i / 4).toFixed(2), padding - 28, y + 4);
  }
  ctx.stroke();

  // Diagonal chance line (FPR = TPR)
  ctx.strokeStyle = "#cbd5e1";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(padding, h - padding);
  ctx.lineTo(w - padding, padding);
  ctx.stroke();
  ctx.setLineDash([]);

  // Plot ROC Curve
  ctx.strokeStyle = "#0284c7";
  ctx.lineWidth = 2.5;
  ctx.beginPath();

  rocData.fpr.forEach((fpr, idx) => {
    const tpr = rocData.tpr[idx];
    const x = padding + fpr * (w - 2 * padding);
    const y = h - padding - tpr * (h - 2 * padding);

    if (idx === 0) {
      ctx.moveTo(x, y);
    } else {
      ctx.lineTo(x, y);
    }
  });
  ctx.stroke();

  // Axis titles
  ctx.fillStyle = "#1e293b";
  ctx.font = "11px sans-serif";
  ctx.fillText("False Positive Rate (1 - Specificity)", w / 2 - 80, h - 5);
  ctx.save();
  ctx.translate(12, h / 2 + 50);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("True Positive Rate (Sensitivity)", 0, 0);
  ctx.restore();
}


function scoreBandLabel(tier) {
  return ({low: "Low model score", middle: "Middle model score", high: "High model score", "Low Risk": "Low model score", "Moderate Risk": "Middle model score", "High Risk": "High model score"})[tier] || "Unverified score band";
}

async function fetchJSON(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Request failed (${response.status})`);
  return response.json();
}

async function loadActiveModel() {
  const summary = document.getElementById("active-model-summary");
  try {
    const info = await fetchJSON("/api/v1/analytics/model-info");
    summary.textContent = `Active model: ${info.model_name} · ${info.eligible_samples} eligible records from ${info.sites} centers · ${info.training_samples} training / ${info.test_samples} test. Scores are not calibrated.`;
  } catch (error) {
    summary.textContent = "Active model information is unavailable. Refresh to retry.";
  }
}

function renderValidation(data) {
  const tbody = document.getElementById("site-validation-body");
  tbody.replaceChildren();
  data.held_out_sites.forEach(row => {
    const tr = document.createElement("tr");
    [row.site, row.selected_model, row.test_samples,
     `${(row.test_metrics.accuracy * 100).toFixed(1)}%`, row.test_metrics.roc_auc.toFixed(4)].forEach(value => {
      const td = document.createElement("td"); td.textContent = value; tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
  const auc = data.nested_selection_summary.roc_auc;
  document.getElementById("nested-validation-summary").textContent = `Training-only nested 5×3 selection AUC: ${auc.mean.toFixed(4)} ± ${auc.std.toFixed(4)} (fold SD).`;
  const list = document.getElementById("research-limitations");
  list.replaceChildren();
  data.limitations.forEach(text => { const li = document.createElement("li"); li.textContent = text; list.appendChild(li); });
}

function formatModelScore(score) {
  return Number.isFinite(score) ? `${(score * 100).toFixed(1)} / 100` : "Unavailable";
}

function classificationLabel(record) {
  if (record.task_id !== "uci-heart-presence-v1") return "Unverified legacy class";
  return record.prediction === 1 ? "Disease present (model class)" : "Disease absent (model class)";
}
