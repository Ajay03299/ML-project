const DATA = window.SHOWCASE_DATA;

const MODEL_COLORS = {
  XGBoost: "#0f766e",
  LightGBM: "#1d4ed8",
  RandomForest: "#7c3aed",
  HistGradientBoosting: "#d97706",
  DecisionTree: "#db2777",
  Ridge: "#4b5563",
  SeasonalNaive_week: "#9ca3af",
  Persistence: "#cbd5e1",
};

const FIGURE_CATALOG = [
  ["figures", "eda_daily_profile.png", "Daily Traffic Profile", "EDA", "Ajay", "Average weekday vs. weekend diurnal curves showing morning/evening commuter peaks."],
  ["figures", "eda_heatmap_week_hour.png", "Day-of-Week × Hour Heatmap", "EDA", "Ajay", "Traffic intensity across 7 days and 24 hours highlighting weekday rush-hour bands."],
  ["figures", "eda_autocorrelation.png", "Temporal Autocorrelation", "EDA", "Ajay", "Strong short-term lag correlation alongside 24-hour and 168-hour (weekly) seasonality."],
  ["figures", "eda_corr_vs_distance.png", "Sensor Correlation vs. Distance", "EDA", "Ajay", "Pairwise flow correlation vs. geographic distance across the 60 Madrid sensors."],
  ["figures", "eda_sensors.png", "Sensor Flow Distributions", "EDA", "Ajay", "Cross-sensor volume heterogeneity across motorway, primary, secondary, and residential roads."],
  ["figures", "eda_trend.png", "Long-Term Volume Trend", "EDA", "Ajay", "Multi-month flow evolution from June 2022 to October 2023 including summer dip and holidays."],
  ["figures", "eda_missingness.png", "Missingness & Fault Screening", "EDA", "Ajay", "Data completeness profile showing 0.87% missing/faulty share after cleaning."],
  ["figures", "ajay_dt_depth_curve.png", "Decision Tree Depth Curve", "Decision Tree", "Ajay", "Train vs. validation MAE across tree depths showing bias–variance trade-off."],
  ["figures", "ajay_dt_pruning.png", "Cost-Complexity Pruning", "Decision Tree", "Ajay", "Validation error under post-pruning ccp_alpha regularization."],
  ["figures", "ajay_dt_importance.png", "Decision Tree Feature Importance", "Decision Tree", "Ajay", "Dominant split features for the tuned single Decision Tree."],
  ["figures", "ajay_dt_top_levels.png", "Top Decision Tree Splits", "Decision Tree", "Ajay", "Interpretable top levels of the fitted Decision Tree showing primary flow thresholds."],
  ["figures", "pragun_rf_trees.png", "Random Forest Trees vs. Val MAE", "Random Forest & PCA", "Pragun", "Validation MAE drops steeply up to 100 trees (~41.0 veh/h) and flattens past 100–200 trees."],
  ["figures", "pragun_rf_importance.png", "RF Impurity vs. Permutation Importance", "Random Forest & PCA", "Pragun", "Permutation importance confirms flow_lag0 (~265 veh/h) dominates over flow_lastweek (~80)."],
  ["figures", "pragun_pca_scree.png", "PCA Scree & Cumulative Variance", "Random Forest & PCA", "Pragun", "14 / 18 / 24 components (of 32) capture 90% / 95% / 99% of standardized feature variance."],
  ["figures", "pragun_pca_loadings.png", "PCA Top Component Loadings", "Random Forest & PCA", "Pragun", "PC1 tracks overall volume, PC2 diurnal phase, PC3 day/night ramp, and PC4 weekday/weekend regime."],
  ["figures", "pragun_pca_projection.png", "PCA 2D Traffic Projection", "Random Forest & PCA", "Pragun", "Low-dimensional projection of Madrid traffic states colored by target flow intensity."],
  ["figures", "pragun_pca_vs_k.png", "PCA Downstream Error vs. Components", "Random Forest & PCA", "Pragun", "Even at 99% variance, PCA hurts both Ridge (+18.0%) and Random Forest (+17.8%)."],
  ["figures", "anirudh_boosting_rounds.png", "XGBoost & LightGBM Boosting Rounds", "Boosting", "Anirudh", "Validation early-stopping convergence curves for tuned XGBoost and LightGBM."],
  ["bhavesh", "boosting_rounds.png", "Boosting Validation Curves (v2)", "Boosting", "Bhavesh", "Validation MAE progression across boosting iterations for AdaBoost, GB, and HistGB."],
  ["bhavesh", "boosting_rounds_tail.png", "Boosting Tail Convergence", "Boosting", "Bhavesh", "Zoomed late-stage boosting convergence verifying stability without overfitting."],
  ["bhavesh", "frozen_daily_gains.png", "Daily MAE Gains Over Baseline", "Boosting", "Bhavesh", "Consistent day-by-day test MAE improvements of boosted models over the Ridge baseline."],
  ["figures", "analysis_a_ablation_heatmap.png", "Analysis A: Feature Group Ablation", "Analyses", "Pragun", "Test MAE % change when removing each feature group across 6 tuned models (100k train rows)."],
  ["bhavesh", "analysis_c_cost_vs_error.png", "Analysis C: Compute Cost vs. Error", "Analyses", "Bhavesh", "Pareto frontier of test MAE against training time, inference latency, and model footprint."],
  ["bhavesh", "analysis_c_scaling.png", "Analysis C: Training Data Scaling", "Analyses", "Bhavesh", "Test MAE and training cost scaling as training sample size increases."],
];

const state = {
  live: false,
  apiStatus: null,
  leaderboard: DATA.leaderboard,
  familyFilter: "All",
  sortKey: "test_MAE",
  sortAsc: true,
  selectedModel: null,
  selectedSensorId: DATA.sensors[0]?.id,
  activeLiveModels: ["XGBoost", "LightGBM", "RandomForest", "Ridge"],
  lastDayData: null,
  lastBatchCsv: null,
  galleryFilter: "All",
};

const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? "—" : Number(v).toFixed(d));
const fmtSize = (kb) => {
  if (kb === null || kb === undefined) return "—";
  if (kb >= 1024 * 1024) return `${(kb / (1024 * 1024)).toFixed(2)} GB`;
  if (kb >= 1024) return `${(kb / 1024).toFixed(1)} MB`;
  return `${Number(kb).toFixed(1)} KB`;
};

function downloadText(filename, text, mime = "text/csv;charset=utf-8") {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

/* ---------- Navigation & Lightbox ---------- */
function switchTab(tabId) {
  document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabId}`));
}
document.getElementById("main-nav").addEventListener("click", (e) => {
  const btn = e.target.closest(".nav-btn");
  if (btn) switchTab(btn.dataset.tab);
});
document.addEventListener("click", (e) => {
  const jump = e.target.closest("[data-jump]");
  if (jump) switchTab(jump.dataset.jump);
  const img = e.target.closest(".clickable-img");
  if (img) openLightbox(img.src, img.dataset.title || img.alt, img.dataset.caption || "");
});

const lightbox = document.getElementById("lightbox");
function openLightbox(src, title, caption) {
  document.getElementById("lightbox-img").src = src;
  document.getElementById("lightbox-title").textContent = title || "";
  document.getElementById("lightbox-caption").textContent = caption || "";
  lightbox.classList.add("open");
  lightbox.setAttribute("aria-hidden", "false");
}
function closeLightbox() {
  lightbox.classList.remove("open");
  lightbox.setAttribute("aria-hidden", "true");
}
document.getElementById("lightbox-close").addEventListener("click", closeLightbox);
lightbox.addEventListener("click", (e) => { if (e.target === lightbox) closeLightbox(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeLightbox(); });

/* ---------- Overview ---------- */
function renderOverview() {
  const lb = state.leaderboard;
  const best = lb[0];
  const ridge = lb.find((r) => r.model === "Ridge");
  const kpis = [
    { label: "Best Test MAE", val: `${fmt(best.test_MAE, 2)} veh/h`, sub: `${best.model} (${best.owner})` },
    { label: "Gain vs. Best Baseline", val: `+${fmt(best.vs_ridge_pct, 1)}%`, sub: `vs. Ridge (${fmt(ridge?.test_MAE, 2)} veh/h)` },
    { label: "Top Test R² / WAPE", val: `${fmt(best.test_R2, 3)} / ${fmt(best.test_WAPE * 100, 1)}%`, sub: "60-minute ahead forecast" },
    { label: "Models Benchmarked", val: `${lb.length}`, sub: "5 baselines + 9 ML pipelines" },
    { label: "Madrid Panel Scale", val: "60 × 12,432", sub: "0.87% missing · 32 features" },
  ];
  document.getElementById("overview-kpis").innerHTML = kpis
    .map((k) => `<div class="kpi-card"><div class="kpi-label">${k.label}</div><div class="kpi-val">${k.val}</div><div class="kpi-sub">${k.sub}</div></div>`)
    .join("");
  renderHorizontalBarChart("overview-chart", lb);
}

function renderHorizontalBarChart(containerId, rows) {
  const maxVal = Math.max(...rows.map((r) => r.test_MAE || 0), 1);
  const rowH = 30, padL = 170, padR = 74, width = 920;
  const height = rows.length * rowH + 26;
  const barW = width - padL - padR;
  const colors = { Boosting: "#0f766e", "Trees & RF": "#1d4ed8", PCA: "#7c3aed", Baseline: "#9ca3af" };

  const bars = rows
    .map((r, i) => {
      const y = 10 + i * rowH;
      const w = ((r.test_MAE || 0) / maxVal) * barW;
      return `
        <g>
          <text x="${padL - 12}" y="${y + 16}" text-anchor="end" font-size="12" fill="#111827" font-weight="${i < 3 ? 600 : 400}">${r.model}</text>
          <rect x="${padL}" y="${y + 4}" width="${Math.max(w, 2)}" height="16" rx="4" fill="${colors[r.family] || "#4b5563"}" opacity="0.9"></rect>
          <text x="${padL + w + 8}" y="${y + 16}" font-size="12" fill="#374151" font-family="JetBrains Mono, monospace">${fmt(r.test_MAE, 2)}</text>
        </g>`;
    })
    .join("");
  document.getElementById(containerId).innerHTML = `<svg viewBox="0 0 ${width} ${height}" width="100%" style="max-width:${width}px;display:block;">${bars}</svg>`;
}

/* ---------- Leaderboard & Tuning ---------- */
function renderLeaderboard() {
  let rows = [...state.leaderboard];
  if (state.familyFilter !== "All") rows = rows.filter((r) => r.family === state.familyFilter);
  const key = state.sortKey;
  rows.sort((a, b) => {
    const va = a[key] ?? (state.sortAsc ? 1e12 : -1e12);
    const vb = b[key] ?? (state.sortAsc ? 1e12 : -1e12);
    if (typeof va === "string") return state.sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
    return state.sortAsc ? va - vb : vb - va;
  });

  document.querySelector("#leaderboard-table tbody").innerHTML = rows
    .map((r) => {
      const vs = r.vs_ridge_pct;
      const vsCls = vs > 0.05 ? "badge-pos" : vs < -0.05 ? "badge-neg" : "badge-zero";
      const vsTxt = vs === null ? "—" : `${vs > 0 ? "+" : ""}${fmt(vs, 1)}%`;
      return `
        <tr data-model="${r.model}" class="${state.selectedModel === r.model ? "selected" : ""}">
          <td><strong>${r.model}</strong></td>
          <td><span class="pill">${r.family}</span></td>
          <td>${r.owner}</td>
          <td class="num"><strong>${fmt(r.test_MAE, 2)}</strong></td>
          <td class="num">${fmt(r.test_RMSE, 2)}</td>
          <td class="num">${fmt(r.test_R2, 3)}</td>
          <td class="num">${r.test_WAPE != null ? `${fmt(r.test_WAPE * 100, 1)}%` : "—"}</td>
          <td class="num">${fmt(r.val_MAE, 2)}</td>
          <td class="num ${vsCls}">${vsTxt}</td>
          <td class="num">${fmt(r.train_time_s, 2)}</td>
          <td class="num">${fmtSize(r.model_size_kb)}</td>
        </tr>`;
    })
    .join("");
}

document.getElementById("family-filters").addEventListener("click", (e) => {
  const btn = e.target.closest(".filter-btn");
  if (!btn) return;
  state.familyFilter = btn.dataset.family;
  document.querySelectorAll("#family-filters .filter-btn").forEach((b) => b.classList.toggle("active", b === btn));
  renderLeaderboard();
});
document.querySelector("#leaderboard-table thead").addEventListener("click", (e) => {
  const th = e.target.closest("th[data-sort]");
  if (!th) return;
  const k = th.dataset.sort;
  if (state.sortKey === k) state.sortAsc = !state.sortAsc;
  else { state.sortKey = k; state.sortAsc = k !== "test_R2" && k !== "vs_ridge_pct"; }
  renderLeaderboard();
});
document.querySelector("#leaderboard-table tbody").addEventListener("click", (e) => {
  const tr = e.target.closest("tr[data-model]");
  if (!tr) return;
  state.selectedModel = tr.dataset.model;
  renderLeaderboard();
  renderTuningInspector(state.selectedModel);
});

function renderTuningInspector(model) {
  const box = document.getElementById("tuning-inspector");
  const item = state.leaderboard.find((r) => r.model === model);
  const rows = DATA.tuning[model] || [];
  box.style.display = "block";
  document.getElementById("tuning-title").textContent = `${model} — Hyperparameters & Tuning`;
  document.getElementById("tuning-owner").textContent = `Owner: ${item?.owner || "Team"}`;
  document.getElementById("tuning-params").textContent = item?.best_params
    ? JSON.stringify(item.best_params, null, 2)
    : "No separate best_params JSON (heuristic baseline).";

  const wrap = document.getElementById("tuning-table-wrap");
  if (!rows.length) {
    wrap.innerHTML = `<p class="muted">No tuning grid CSV recorded for ${model}.</p>`;
    return;
  }
  const cols = Object.keys(rows[0]);
  wrap.innerHTML = `
    <table class="data-table">
      <thead><tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr></thead>
      <tbody>
        ${rows.map((r) => `<tr>${cols.map((c) => `<td>${typeof r[c] === "number" ? fmt(r[c], Number.isInteger(r[c]) ? 0 : 3) : r[c] ?? "null"}</td>`).join("")}</tr>`).join("")}
      </tbody>
    </table>`;
}

/* ---------- Sensor Map ---------- */
function roadColor(hw = "") {
  if (hw.includes("motorway") || hw.includes("trunk")) return "#dc2626";
  if (hw.includes("primary")) return "#0f766e";
  if (hw.includes("secondary")) return "#2563eb";
  return "#6b7280";
}

function renderSensorMap() {
  const sensors = DATA.sensors.filter((s) => s.lat && s.lon);
  if (!sensors.length) return;
  const lons = sensors.map((s) => s.lon), lats = sensors.map((s) => s.lat);
  const minLon = Math.min(...lons), maxLon = Math.max(...lons);
  const minLat = Math.min(...lats), maxLat = Math.max(...lats);
  const W = 310, H = 270, pad = 22;

  const circles = sensors
    .map((s) => {
      const x = pad + ((s.lon - minLon) / (maxLon - minLon || 1)) * (W - 2 * pad);
      const y = H - pad - ((s.lat - minLat) / (maxLat - minLat || 1)) * (H - 2 * pad);
      const isSel = s.id === state.selectedSensorId;
      return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${isSel ? 7 : 4.5}"
        fill="${roadColor(s.highway)}" stroke="${isSel ? "#111827" : "#ffffff"}" stroke-width="${isSel ? 2.2 : 1.2}"
        style="cursor:pointer" data-sid="${s.id}">
        <title>Sensor ${s.id} (${s.highway}, mean ${s.mean_flow} veh/h)</title>
      </circle>`;
    })
    .join("");

  const box = document.getElementById("sensor-map");
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="display:block;">${circles}</svg>`;
  box.querySelectorAll("circle[data-sid]").forEach((c) => {
    c.addEventListener("click", () => {
      state.selectedSensorId = Number(c.dataset.sid);
      document.getElementById("sensor-select").value = String(state.selectedSensorId);
      renderSensorMap();
      updateExplorer();
    });
  });
}

/* ---------- Live / Offline Explorer ---------- */
function renderModelChips() {
  const avail = state.apiStatus.models;
  state.activeLiveModels = state.activeLiveModels.filter((m) => avail.includes(m));
  if (!state.activeLiveModels.length) state.activeLiveModels = avail.slice(0, 3);

  document.getElementById("live-model-chips").innerHTML = avail
    .map((m) => {
      const on = state.activeLiveModels.includes(m);
      return `<button class="model-chip ${on ? "active" : ""}" data-m="${m}">
        <span class="chip-swatch" style="background:${MODEL_COLORS[m] || "#4b5563"}"></span>${m}
      </button>`;
    })
    .join("");
}

document.getElementById("live-model-chips").addEventListener("click", (e) => {
  const btn = e.target.closest(".model-chip");
  if (!btn) return;
  const m = btn.dataset.m;
  if (state.activeLiveModels.includes(m)) {
    if (state.activeLiveModels.length > 1) state.activeLiveModels = state.activeLiveModels.filter((x) => x !== m);
  } else {
    state.activeLiveModels.push(m);
  }
  renderModelChips();
  updateExplorer();
});

function initExplorerControls() {
  const sSel = document.getElementById("sensor-select");
  sSel.innerHTML = DATA.sensors
    .map((s) => `<option value="${s.id}">Sensor ${s.id} · ${s.highway || "road"} (${s.mean_flow} veh/h)</option>`)
    .join("");

  const dates = state.live
    ? state.apiStatus.dates
    : [...new Set(DATA.timestamps.slice(168, -1).map((t) => t.slice(0, 10)))];
  const dSel = document.getElementById("date-select");
  dSel.innerHTML = dates.map((d) => `<option value="${d}">${d}</option>`).join("");
  dSel.value = dates[Math.max(0, dates.length - 3)] || dates[0];

  const hSel = document.getElementById("hour-select");
  hSel.innerHTML = Array.from({ length: 24 }, (_, h) => `<option value="${h}">${String(h).padStart(2, "0")}:00</option>`).join("");
  hSel.value = "14";

  sSel.addEventListener("change", () => {
    state.selectedSensorId = Number(sSel.value);
    renderSensorMap();
    updateExplorer();
  });
  dSel.addEventListener("change", updateExplorer);
  hSel.addEventListener("change", updateExplorer);

  document.getElementById("btn-export-day").addEventListener("click", () => {
    if (!state.lastDayData) return;
    const d = state.lastDayData;
    const header = ["target_time", "actual", ...d.models, "ensemble_consensus", "band_min", "band_max"].join(",");
    const body = d.rows
      .map((r) => [r.target_time, r.actual, ...d.models.map((m) => r.preds[m]), r.consensus, r.band_min, r.band_max].join(","))
      .join("\n");
    downloadText(`madrid_forecast_s${d.sensor}_${d.date}.csv`, `${header}\n${body}\n`);
  });

  renderSensorMap();
  updateExplorer();
}

async function updateExplorer() {
  if (state.live) await updateExplorerLive();
  else updateExplorerOffline();
}

async function updateExplorerLive() {
  const sid = Number(document.getElementById("sensor-select").value);
  const date = document.getElementById("date-select").value;
  const hour = Number(document.getElementById("hour-select").value);
  const modelsParam = state.activeLiveModels.join(",");
  const sensorMeta = DATA.sensors.find((s) => s.id === sid) || DATA.sensors[0];
  document.getElementById("map-selected-pill").textContent = `Sensor ${sid}`;

  const [dayRes, ptRes] = await Promise.all([
    fetch(`/api/live_day?sensor=${sid}&date=${date}&models=${encodeURIComponent(modelsParam)}`).then((r) => r.json()),
    fetch(`/api/live_point?sensor=${sid}&date=${date}&hour=${hour}&models=${encodeURIComponent(modelsParam)}`).then((r) => r.json()),
  ]);

  if (dayRes.error) {
    document.getElementById("series-chart").innerHTML = `<p class="muted">${dayRes.error}</p>`;
    return;
  }
  state.lastDayData = dayRes;

  const cong = ptRes.congestion || dayRes.peak_congestion;
  document.getElementById("sensor-meta-badges").innerHTML = [
    `<span class="pill">Road: ${sensorMeta.highway || "—"}</span>`,
    `<span class="pill">Lanes: ${sensorMeta.lanes ?? "—"}</span>`,
    `<span class="pill">Speed: ${sensorMeta.maxspeed ?? "—"} km/h</span>`,
    `<span class="pill">P95 Cap: ${dayRes.capacity.p95} veh/h</span>`,
    `<span class="congestion-badge" style="background:${cong.color}">${cong.level} (${cong.pct_cap}% of P95)</span>`,
  ].join("");

  if (!ptRes.error) {
    const cards = [
      `<div class="forecast-card actual"><div class="f-label">Observed (${ptRes.target_time.slice(11)})</div><div class="f-val">${fmt(ptRes.actual, 1)}</div><div class="f-err">veh/h · origin ${ptRes.origin_time.slice(11)}</div></div>`,
      ...Object.entries(ptRes.predictions).map(([m, p]) => `
        <div class="forecast-card">
          <div class="f-label"><span class="chip-swatch" style="background:${MODEL_COLORS[m] || "#4b5563"};margin-right:5px;"></span>${m}</div>
          <div class="f-val">${fmt(p.pred, 1)}</div>
          <div class="f-err">Abs err: ${fmt(p.abs_err, 1)} veh/h</div>
        </div>`),
    ];
    document.getElementById("forecast-cards").innerHTML = cards.join("");

    // Feature Inspector
    const fEntries = Object.entries(ptRes.features);
    document.getElementById("feature-inspector-wrap").innerHTML = `
      <table class="data-table">
        <thead><tr><th>Feature</th><th class="num">Value</th></tr></thead>
        <tbody>${fEntries.map(([k, v]) => `<tr><td><code>${k}</code></td><td class="num">${v}</td></tr>`).join("")}</tbody>
      </table>`;
  } else {
    document.getElementById("forecast-cards").innerHTML = `<p class="muted">${ptRes.error}</p>`;
  }

  // Multi-model 24h day chart with uncertainty band
  renderLiveDayChart(dayRes);

  // Day metrics table
  const mRows = Object.entries(dayRes.metrics)
    .sort((a, b) => a[1].MAE - b[1].MAE)
    .map(([m, met]) => `
      <tr>
        <td><strong>${m === "EnsembleMean" ? "Ensemble Consensus" : m}</strong></td>
        <td class="num"><strong>${fmt(met.MAE, 2)}</strong></td>
        <td class="num">${fmt(met.RMSE, 2)}</td>
        <td class="num">${fmt(met.R2, 3)}</td>
        <td class="num">${fmt(met.WAPE * 100, 1)}%</td>
      </tr>`)
    .join("");
  document.getElementById("day-metrics-pill").textContent = `${dayRes.rows.length} / 24 valid hours`;
  document.getElementById("day-metrics-wrap").innerHTML = `
    <table class="data-table">
      <thead><tr><th>Model</th><th class="num">Day MAE</th><th class="num">RMSE</th><th class="num">R²</th><th class="num">WAPE</th></tr></thead>
      <tbody>${mRows}</tbody>
    </table>`;
}

function renderLiveDayChart(dayRes) {
  const rows = dayRes.rows;
  const W = 720, H = 240, padL = 48, padR = 20, padT = 16, padB = 28;
  const vals = [];
  rows.forEach((r) => {
    vals.push(r.actual, r.band_min, r.band_max);
    dayRes.models.forEach((m) => vals.push(r.preds[m]));
  });
  const maxY = Math.max(...vals, 10) * 1.1;
  const xOf = (i) => padL + (i / Math.max(rows.length - 1, 1)) * (W - padL - padR);
  const yOf = (v) => padT + (1 - Math.max(0, v) / (maxY || 1)) * (H - padT - padB);

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => {
    const v = maxY * f, y = yOf(v);
    return `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#f3f4f6" />
            <text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="10" fill="#9ca3af">${Math.round(v)}</text>`;
  }).join("");

  const xTicks = rows.map((r, i) => (i % 3 === 0 ? `<text x="${xOf(i)}" y="${H - 8}" text-anchor="middle" font-size="10" fill="#9ca3af">${r.label}</text>` : "")).join("");

  // Shaded min-max ensemble uncertainty band
  const upper = rows.map((r, i) => `${xOf(i).toFixed(1)},${yOf(r.band_max).toFixed(1)}`).join(" ");
  const lower = [...rows].reverse().map((r, ri) => `${xOf(rows.length - 1 - ri).toFixed(1)},${yOf(r.band_min).toFixed(1)}`).join(" ");
  const bandPoly = dayRes.models.length >= 2
    ? `<polygon points="${upper} ${lower}" fill="#0f766e" opacity="0.10" />`
    : "";

  const modelLines = dayRes.models.map((m) => {
    const pts = rows.map((r, i) => `${xOf(i).toFixed(1)},${yOf(r.preds[m]).toFixed(1)}`).join(" ");
    return `<polyline fill="none" stroke="${MODEL_COLORS[m] || "#4b5563"}" stroke-width="1.8" stroke-dasharray="${m === "Ridge" || m === "Persistence" ? "4 3" : "none"}" points="${pts}" />`;
  }).join("");

  const actualPts = rows.map((r, i) => `${xOf(i).toFixed(1)},${yOf(r.actual).toFixed(1)}`).join(" ");

  document.getElementById("series-chart").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" width="100%" style="display:block;">
      ${yTicks}
      ${bandPoly}
      ${modelLines}
      <polyline fill="none" stroke="#111827" stroke-width="2.4" points="${actualPts}" />
      ${xTicks}
    </svg>`;

  document.getElementById("series-legend").innerHTML = [
    `<span><i class="dot" style="background:#111827"></i>Actual Observed</span>`,
    ...dayRes.models.map((m) => `<span><i class="dot" style="background:${MODEL_COLORS[m] || "#4b5563"}"></i>${m}</span>`),
    dayRes.models.length >= 2 ? `<span><i class="dot" style="background:rgba(15,118,110,0.28)"></i>Model Spread Band</span>` : "",
  ].join("");
}

function updateExplorerOffline() {
  const sid = Number(document.getElementById("sensor-select").value);
  const date = document.getElementById("date-select").value;
  const hour = String(document.getElementById("hour-select").value).padStart(2, "0");
  const sensor = DATA.sensors.find((s) => s.id === sid) || DATA.sensors[0];
  let pos = DATA.timestamps.indexOf(`${date} ${hour}:00`);
  if (pos < 168) pos = 168;
  if (pos >= DATA.timestamps.length - 1) pos = DATA.timestamps.length - 2;

  const history = [];
  for (let t = pos - 23; t <= pos; t++) history.push({ label: DATA.timestamps[t].slice(11), flow: sensor.series[t] });
  const actual = sensor.series[pos + 1], lag0 = sensor.series[pos], yest = sensor.series[pos + 1 - 24], lw = sensor.series[pos + 1 - 168];

  document.getElementById("map-selected-pill").textContent = `Sensor ${sensor.id}`;
  document.getElementById("sensor-meta-badges").innerHTML = [
    `Road: ${sensor.highway || "—"}`, `Lanes: ${sensor.lanes ?? "—"}`, `Mean Flow: ${sensor.mean_flow} veh/h`,
  ].map((t) => `<span class="pill">${t}</span>`).join("");

  const forecasts = { "Persistence": lag0, "Yesterday": yest, "Last Week": lw };
  document.getElementById("forecast-cards").innerHTML = [
    `<div class="forecast-card actual"><div class="f-label">Actual Target</div><div class="f-val">${fmt(actual, 1)}</div><div class="f-err">veh/h</div></div>`,
    ...Object.entries(forecasts).map(([k, v]) => `<div class="forecast-card"><div class="f-label">${k}</div><div class="f-val">${fmt(v, 1)}</div><div class="f-err">Abs err: ${actual != null && v != null ? fmt(Math.abs(v - actual), 1) : "—"}</div></div>`),
  ].join("");

  const W = 720, H = 210, padL = 48, padR = 20, padT = 16, padB = 28;
  const maxY = Math.max(...history.map((h) => h.flow || 0), actual || 0, 10) * 1.1;
  const xOf = (i) => padL + (i / history.length) * (W - padL - padR);
  const yOf = (v) => padT + (1 - v / maxY) * (H - padT - padB);
  const pts = history.map((h, i) => (h.flow == null ? null : `${xOf(i)},${yOf(h.flow)}`)).filter(Boolean).join(" ");
  document.getElementById("series-chart").innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%"><polyline fill="none" stroke="#111827" stroke-width="2" points="${pts}" /></svg>`;
}

/* ---------- What-If Simulator & Batch CSV ---------- */
function initWhatIfAndBatch() {
  const wiS = document.getElementById("wi-sensor");
  const wiD = document.getElementById("wi-date");
  const wiH = document.getElementById("wi-hour");
  const bM = document.getElementById("batch-model");

  wiS.innerHTML = DATA.sensors.map((s) => `<option value="${s.id}">Sensor ${s.id} · ${s.highway || "road"}</option>`).join("");
  const dates = state.live ? state.apiStatus.dates : ["2023-10-25"];
  wiD.innerHTML = dates.map((d) => `<option value="${d}">${d}</option>`).join("");
  wiD.value = dates[Math.max(0, dates.length - 3)] || dates[0];
  wiH.innerHTML = Array.from({ length: 24 }, (_, h) => `<option value="${h}">${String(h).padStart(2, "0")}:00</option>`).join("");
  wiH.value = "8";

  const models = state.live ? state.apiStatus.models : ["XGBoost", "LightGBM", "RandomForest"];
  bM.innerHTML = models.map((m) => `<option value="${m}">${m}</option>`).join("");

  const bindSlider = (id, outId, fmtFn) => {
    const el = document.getElementById(id);
    el.addEventListener("input", () => { document.getElementById(outId).textContent = fmtFn(el.value); });
  };
  bindSlider("sl-flow-scale", "val-flow-scale", (v) => `${Number(v) > 0 ? "+" : ""}${v}%`);
  bindSlider("sl-seasonal-scale", "val-seasonal-scale", (v) => `${Number(v) > 0 ? "+" : ""}${v}%`);
  bindSlider("sl-nbr-scale", "val-nbr-scale", (v) => `${Number(v) > 0 ? "+" : ""}${v}%`);
  bindSlider("sl-hour-ov", "val-hour-ov", (v) => (Number(v) < 0 ? "Base" : `${String(v).padStart(2, "0")}:00`));

  document.getElementById("btn-reset-whatif").addEventListener("click", () => {
    ["sl-flow-scale", "sl-seasonal-scale", "sl-nbr-scale"].forEach((id) => { document.getElementById(id).value = "0"; });
    document.getElementById("sl-hour-ov").value = "-1";
    document.getElementById("val-flow-scale").textContent = "0%";
    document.getElementById("val-seasonal-scale").textContent = "0%";
    document.getElementById("val-nbr-scale").textContent = "0%";
    document.getElementById("val-hour-ov").textContent = "Base";
    document.getElementById("chk-weekend").checked = false;
    document.getElementById("chk-holiday").checked = false;
    if (state.live) runWhatIf();
  });

  document.getElementById("btn-run-whatif").addEventListener("click", runWhatIf);
  document.getElementById("btn-run-batch").addEventListener("click", runBatchPredict);
  document.getElementById("btn-download-batch").addEventListener("click", () => {
    if (state.lastBatchCsv) downloadText("madrid_batch_predictions.csv", state.lastBatchCsv);
  });

  if (state.live) runWhatIf();
}

async function runWhatIf() {
  if (!state.live) return;
  const hourOv = Number(document.getElementById("sl-hour-ov").value);
  const payload = {
    sensor: Number(document.getElementById("wi-sensor").value),
    date: document.getElementById("wi-date").value,
    hour: Number(document.getElementById("wi-hour").value),
    models: state.apiStatus.models.filter((m) => m !== "Persistence" && m !== "SeasonalNaive_week"),
    overrides: {
      flow_scale_pct: Number(document.getElementById("sl-flow-scale").value),
      seasonal_scale_pct: Number(document.getElementById("sl-seasonal-scale").value),
      neighbor_scale_pct: Number(document.getElementById("sl-nbr-scale").value),
      target_hour: hourOv >= 0 ? hourOv : null,
      is_weekend: document.getElementById("chk-weekend").checked ? true : null,
      is_holiday: document.getElementById("chk-holiday").checked ? true : null,
    },
  };

  const res = await fetch("/api/what_if", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  }).then((r) => r.json());

  const box = document.getElementById("whatif-results");
  if (res.error) { box.innerHTML = `<p class="muted">${res.error}</p>`; return; }

  const rowsHtml = res.results
    .map((r) => {
      const cls = r.delta > 0.5 ? "badge-neg" : r.delta < -0.5 ? "badge-pos" : "badge-zero";
      return `
        <tr>
          <td><strong>${r.model}</strong></td>
          <td class="num">${fmt(r.baseline, 1)}</td>
          <td class="num"><strong>${fmt(r.scenario, 1)}</strong></td>
          <td class="num ${cls}">${r.delta > 0 ? "+" : ""}${fmt(r.delta, 1)} (${r.delta_pct > 0 ? "+" : ""}${fmt(r.delta_pct, 1)}%)</td>
          <td><span class="congestion-badge" style="background:${r.congestion.color}">${r.congestion.level} (${r.congestion.pct_cap}%)</span></td>
        </tr>`;
    })
    .join("");

  box.innerHTML = `
    <div class="sensor-badges" style="margin-bottom:10px;">
      <span class="pill">Target: ${res.target_time}</span>
      <span class="pill">Actual Observed: ${fmt(res.actual, 1)} veh/h</span>
      <span class="pill">Sensor P95 Capacity: ${res.capacity.p95} veh/h</span>
    </div>
    <div class="table-wrap">
      <table class="data-table">
        <thead><tr><th>Trained Model</th><th class="num">Baseline Forecast</th><th class="num">Scenario Forecast</th><th class="num">Change (veh/h)</th><th>Congestion Status</th></tr></thead>
        <tbody>${rowsHtml}</tbody>
      </table>
    </div>`;
}

async function runBatchPredict() {
  if (!state.live) return;
  const fileInput = document.getElementById("batch-file");
  const model = document.getElementById("batch-model").value;
  let csvText = "";
  if (fileInput.files && fileInput.files[0]) {
    csvText = await fileInput.files[0].text();
  } else {
    // Auto-fetch the 15-row held-out sample if user clicks Run directly!
    csvText = await fetch("/api/sample_csv?n=15").then((r) => r.text());
  }

  const res = await fetch("/api/batch_predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model, csv_text: csvText }),
  }).then((r) => r.json());

  const wrap = document.getElementById("batch-table-wrap");
  const sum = document.getElementById("batch-summary");
  if (res.error) { sum.style.display = "none"; wrap.innerHTML = `<p class="muted">${res.error}</p>`; return; }

  state.lastBatchCsv = res.csv;
  document.getElementById("btn-download-batch").style.display = "inline-flex";

  if (res.metrics) {
    sum.style.display = "grid";
    sum.innerHTML = [
      { l: "Batch Model", v: res.model, s: `${res.n_rows} rows scored` },
      { l: "Batch MAE", v: `${fmt(res.metrics.MAE, 2)}`, s: "veh/h" },
      { l: "Batch RMSE", v: `${fmt(res.metrics.RMSE, 2)}`, s: "veh/h" },
      { l: "Batch R² / WAPE", v: `${fmt(res.metrics.R2, 3)}`, s: `WAPE ${fmt(res.metrics.WAPE * 100, 1)}%` },
    ].map((k) => `<div class="kpi-card"><div class="kpi-label">${k.l}</div><div class="kpi-val">${k.v}</div><div class="kpi-sub">${k.s}</div></div>`).join("");
  } else {
    sum.style.display = "none";
  }

  const cols = Object.keys(res.rows[0] || {});
  wrap.innerHTML = `
    <table class="data-table">
      <thead><tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr></thead>
      <tbody>${res.rows.map((r) => `<tr>${cols.map((c) => `<td>${r[c] ?? "—"}</td>`).join("")}</tr>`).join("")}</tbody>
    </table>`;
}

/* ---------- Ablation, PCA & Gallery ---------- */
function heatColor(delta) {
  if (delta > 0) return `rgba(185, 28, 28, ${Math.min(0.82, 0.08 + (delta / 45) * 0.75).toFixed(2)})`;
  return `rgba(15, 118, 110, ${Math.min(0.45, 0.08 + (Math.abs(delta) / 5) * 0.35).toFixed(2)})`;
}

function renderAblation() {
  const { models, full_mae, matrix } = DATA.ablation;
  const header = `<tr><th>Variant</th><th>Feats</th>${models.map((m) => `<th>${m}<br/><span style="font-weight:400;color:#6b7280">full ${fmt(full_mae[m], 1)}</span></th>`).join("")}</tr>`;
  const body = matrix.map((row) => {
    const cells = models.map((m) => {
      const c = row.cells[m];
      if (!c) return "<td>—</td>";
      return `<td style="background:${heatColor(c.delta_pct)};color:${c.delta_pct > 25 ? "#fff" : "#111827"}" title="${m} (${row.variant}): test MAE ${c.test_MAE} veh/h">${c.delta_pct > 0 ? "+" : ""}${fmt(c.delta_pct, 1)}%</td>`;
    }).join("");
    return `<tr><td class="variant-col">${row.variant}</td><td>${row.n_features}</td>${cells}</tr>`;
  }).join("");
  document.getElementById("ablation-matrix-wrap").innerHTML = `<table class="heat-table"><thead>${header}</thead><tbody>${body}</tbody></table>`;
}

function renderPcaChart() {
  const order = [2, 3, 5, 8, 10, 0.9, 15, 0.95, 20, 0.99];
  const labelOf = (k) => (k < 1 ? `${Math.round(k * 100)}%` : `${k}`);
  const ridgeMap = new Map(DATA.pca_ridge.map((r) => [Number(r.n_components), r.val_MAE]));
  const rfMap = new Map(DATA.pca_rf.map((r) => [Number(r.n_components), r.val_MAE]));
  const W = 520, H = 220, padL = 46, padR = 20, padT = 18, padB = 34, maxY = 195;
  const xOf = (i) => padL + (i / (order.length - 1)) * (W - padL - padR);
  const yOf = (v) => padT + (1 - v / maxY) * (H - padT - padB);

  document.getElementById("pca-chart").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" width="100%" style="display:block;">
      ${[0, 50, 100, 150].map((v) => `<line x1="${padL}" y1="${yOf(v)}" x2="${W - padR}" y2="${yOf(v)}" stroke="#f3f4f6" /><text x="${padL - 8}" y="${yOf(v) + 4}" text-anchor="end" font-size="10" fill="#9ca3af">${v}</text>`).join("")}
      <polyline fill="none" stroke="#7c3aed" stroke-width="2" points="${order.map((k, i) => `${xOf(i)},${yOf(ridgeMap.get(k) || 0)}`).join(" ")}" />
      <polyline fill="none" stroke="#0f766e" stroke-width="2" points="${order.map((k, i) => `${xOf(i)},${yOf(rfMap.get(k) || 0)}`).join(" ")}" />
      ${order.map((k, i) => `<text x="${xOf(i)}" y="${H - 10}" text-anchor="middle" font-size="10" fill="#6b7280">${labelOf(k)}</text>`).join("")}
      <text x="${W - 140}" y="22" font-size="11" fill="#7c3aed" font-weight="600">● PCA_Ridge (val MAE)</text>
      <text x="${W - 140}" y="38" font-size="11" fill="#0f766e" font-weight="600">● PCA_RandomForest</text>
    </svg>`;
}

function renderGallery() {
  const items = state.galleryFilter === "All" ? FIGURE_CATALOG : FIGURE_CATALOG.filter((f) => f[3] === state.galleryFilter);
  document.getElementById("gallery-grid").innerHTML = items
    .map(([bucket, fname, title, _cat, owner, caption]) => `
      <div class="gallery-card">
        <img src="./assets/${bucket}/${fname}" alt="${title}" class="clickable-img" data-title="${title}" data-caption="${caption}" loading="lazy" />
        <div class="gallery-meta"><div class="gallery-title">${title}</div><span class="pill">${owner}</span></div>
        <p class="gallery-cap">${caption}</p>
      </div>`)
    .join("");
}
document.getElementById("gallery-filters").addEventListener("click", (e) => {
  const btn = e.target.closest(".filter-btn");
  if (!btn) return;
  state.galleryFilter = btn.dataset.cat;
  document.querySelectorAll("#gallery-filters .filter-btn").forEach((b) => b.classList.toggle("active", b === btn));
  renderGallery();
});

/* ---------- Boot & Detect Live ML Backend ---------- */
async function boot() {
  renderOverview();
  renderLeaderboard();
  renderAblation();
  renderPcaChart();
  renderGallery();

  try {
    if (location.protocol.startsWith("http")) {
      const res = await fetch("/api/status");
      if (res.ok) {
        const st = await res.json();
        if (st.live) {
          state.live = true;
          state.apiStatus = st;
        }
      }
    }
  } catch (_) {
    state.live = false;
  }

  const pill = document.getElementById("live-mode-pill");
  const dot = document.getElementById("status-dot");
  if (state.live) {
    dot.classList.add("live");
    pill.classList.add("live");
    pill.textContent = `● Live ML Pipeline Connected · ${state.apiStatus.models.length} Trained Models`;
    document.getElementById("status-sub").textContent = `Live ML Pipeline · ${state.apiStatus.models.length} Models · run ${state.apiStatus.run_id}`;
    document.getElementById("model-picker-card").style.display = "block";
    document.getElementById("live-day-extras").style.display = "grid";
    document.getElementById("btn-export-day").style.display = "inline-flex";
    renderModelChips();
  } else {
    pill.textContent = "○ Offline Snapshot Mode (start uvicorn web_gui.api:app for live ML)";
    document.getElementById("whatif-offline-banner").style.display = "block";
    document.getElementById("series-chart-title").textContent = "24-Hour Observed Traffic History (Offline Snapshot)";
  }

  initExplorerControls();
  initWhatIfAndBatch();
}

boot();
