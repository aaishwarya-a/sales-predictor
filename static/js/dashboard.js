const charts = {};
let historicalSeries = [];
let latestForecasts = [];
let explorerState = { dimension: "category", measure: "sales" };

function fmtCurrency(val, decimals = 0) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: decimals,
    minimumFractionDigits: decimals,
  }).format(Number(val));
}

function destroyChart(key) {
  if (charts[key]) {
    charts[key].destroy();
    delete charts[key];
  }
}

function showStatus(msg, type = "info") {
  const el = document.getElementById("upload-status");
  el.textContent = msg;
  el.className = `status-banner ${type}`;
}

function populateSelect(selectId, items) {
  const sel = document.getElementById(selectId);
  const prev = sel.value;
  sel.innerHTML = "";
  items.forEach((item) => {
    const opt = document.createElement("option");
    opt.value = item;
    opt.textContent = item;
    sel.appendChild(opt);
  });
  if (items.includes(prev)) sel.value = prev;
}

// Tab Navigation
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.add("hidden-tab"));
    btn.classList.add("active");
    const targetId = btn.dataset.tab;
    document.getElementById(targetId).classList.remove("hidden-tab");

    requestAnimationFrame(() => {
      Object.values(charts).forEach((c) => c.resize());
      if (targetId === "tab-simulator") {
        loadStoreProduct();
        runSimulation();
      } else if (targetId === "tab-explorer") {
        drawExplorerChart();
      }
    });
  });
});

async function loadAllDashboardData() {
  const [overviewRes, metricsRes] = await Promise.all([
    fetch("/api/overview"),
    fetch("/api/metrics"),
  ]);
  const overview = await overviewRes.json();
  const metrics = await metricsRes.json();

  renderOverview(overview);
  renderMetrics(metrics);
  buildExplorerPills(overview.explorer_schema);

  const stores = overview.explorer_schema.stores || [];
  const products = overview.explorer_schema.products || [];
  populateSelect("sim-store", stores);
  populateSelect("sim-product", products);
  populateSelect("sp-store", stores);
  populateSelect("sp-product", products);

  await loadForecast();
  await loadStoreProduct();
  await runSimulation();
  await drawExplorerChart();
}

function renderOverview(data) {
  document.getElementById("active-dataset-name").textContent = data.dataset_name;
  const s = data.summary;
  historicalSeries = s.historical_series || [];

  document.getElementById("kpi-total-revenue").textContent = fmtCurrency(s.total_revenue);
  document.getElementById("kpi-orders-meta").textContent =
    `${s.total_completed_orders.toLocaleString()} cleaned transactions`;

  document.getElementById("kpi-avg-monthly").textContent = fmtCurrency(s.average_monthly_sales);
  document.getElementById("kpi-months-meta").textContent = `${s.months_covered} months covered`;

  document.getElementById("kpi-best-month").textContent = s.best_month || "—";
  document.getElementById("kpi-best-rev").textContent = fmtCurrency(s.best_month_revenue);
}

function renderMetrics(data) {
  const bestKey = data.best_model;
  document.getElementById("kpi-best-model").textContent = data.best_model_label || bestKey;
  document.getElementById("kpi-best-rmse").textContent =
    `RMSE: ${data.metrics[bestKey].rmse} | R²: ${data.metrics[bestKey].r2}`;

  const sp = data.split_info;
  document.getElementById("split-description").textContent =
    `Chronological 8-Year Train: ${sp.train_rows.toLocaleString()} rows (${sp.train_range}) → 2-Year Unseen Test: ${sp.test_rows.toLocaleString()} rows (${sp.test_range})`;

  // Full 8-Model Benchmark Table
  const benchmark = data.model_benchmark || [];
  const tbody = document.getElementById("benchmark-tbody");
  tbody.innerHTML = "";
  benchmark.forEach((row) => {
    const tr = document.createElement("tr");
    if (row.selected) tr.className = "best-row";
    tr.innerHTML = `
      <td><strong>${row.label}</strong></td>
      <td>${row.family}</td>
      <td><strong>${row.rmse.toFixed(2)}</strong></td>
      <td>${row.mae.toFixed(2)}</td>
      <td>${row.r2.toFixed(4)}</td>
      <td>${row.train_time_sec.toFixed(2)}s</td>
      <td><span class="${row.selected ? "badge-best" : "badge-rejected"}">${row.decision}</span></td>
      <td class="reason-cell">${row.reason}</td>
    `;
    tbody.appendChild(tr);
  });

  // 8-Model Horizontal RMSE Comparison Chart
  destroyChart("benchRmse");
  charts.benchRmse = new Chart(document.getElementById("benchmarkRmseChart"), {
    type: "bar",
    data: {
      labels: benchmark.map((r) => r.label),
      datasets: [{
        label: "2-Year Test RMSE (Lower is Better)",
        data: benchmark.map((r) => r.rmse),
        backgroundColor: benchmark.map((r) => (r.selected ? "#10b981" : "#64748b")),
        borderRadius: 6,
      }],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { suggestedMin: 380 } },
    },
  });

  // Excluded Candidates (KNN, SVR, ARIMA)
  const exGrid = document.getElementById("excluded-models-grid");
  exGrid.innerHTML = "";
  (data.excluded_candidates || []).forEach((item) => {
    const div = document.createElement("div");
    div.className = "excluded-card";
    div.innerHTML = `<h4>${item.model} — Ruled Out</h4><p>${item.why_excluded}</p>`;
    exGrid.appendChild(div);
  });

  // PCA vs LDA Card
  const pca = data.pca_investigation;
  document.getElementById("pca-summary").innerHTML = `
    <strong>PCA Dimensionality Reduction:</strong> Compressed <strong>${pca.n_input_features}</strong> features
    → <strong>${pca.n_components}</strong> principal components retaining
    <strong>${(pca.cumulative_variance * 100).toFixed(2)}%</strong> variance.<br/>
    <span style="color:#475569;"><strong>Why PCA instead of LDA?</strong> ${pca.why_not_lda}</span>
  `;

  // 2-Year Holdout Test Chart
  const tc = data.test_comparison || [];
  destroyChart("testComp");
  charts.testComp = new Chart(document.getElementById("testComparisonChart"), {
    type: "line",
    data: {
      labels: tc.map((r) => r.year_month),
      datasets: [
        { label: "Actual Sales", data: tc.map((r) => r.actual), borderColor: "#0f172a", borderWidth: 2.5, tension: 0.2 },
        { label: "Linear Regression", data: tc.map((r) => r.linear_regression), borderColor: "#2563eb", borderDash: [5, 4], tension: 0.2 },
        { label: "XGBoost", data: tc.map((r) => r.xgboost), borderColor: "#0f766e", borderWidth: 2.5, tension: 0.2 },
      ],
    },
    options: { responsive: true, maintainAspectRatio: false },
  });

  drawRmseBreakdown("regionRmse", "regionRmseChart", data.region_rmse || []);
  drawRmseBreakdown("catRmse", "categoryRmseChart", data.category_rmse || []);
}

function drawRmseBreakdown(chartKey, canvasId, rows) {
  destroyChart(chartKey);
  charts[chartKey] = new Chart(document.getElementById(canvasId), {
    type: "bar",
    data: {
      labels: rows.map((r) => r.group),
      datasets: [
        { label: "Baseline RMSE", data: rows.map((r) => r.baseline_rmse), backgroundColor: "#94a3b8" },
        { label: "Linear Reg RMSE", data: rows.map((r) => r.linear_rmse), backgroundColor: "#3b82f6" },
        { label: "XGBoost RMSE", data: rows.map((r) => r.xgboost_rmse), backgroundColor: "#10b981" },
      ],
    },
    options: { responsive: true, maintainAspectRatio: false },
  });
}

async function loadForecast() {
  const months = document.getElementById("horizon-select").value;
  const res = await fetch(`/api/forecast?months=${months}`);
  const data = await res.json();
  latestForecasts = data.forecasts || [];

  const recentHist = historicalSeries.slice(-24);
  const histLabels = recentHist.map((r) => r.year_month);
  const futLabels = latestForecasts.map((r) => r.year_month);
  const allLabels = [...histLabels, ...futLabels];

  const histVals = [...recentHist.map((r) => r.sales), ...futLabels.map(() => null)];
  const padNulls = histLabels.slice(0, -1).map(() => null);
  const lastActual = recentHist.length ? recentHist[recentHist.length - 1].sales : null;

  const lrVals = [...padNulls, lastActual, ...latestForecasts.map((r) => r.linear_regression)];
  const xgbVals = [...padNulls, lastActual, ...latestForecasts.map((r) => r.xgboost)];

  destroyChart("forecast");
  charts.forecast = new Chart(document.getElementById("trendForecastChart"), {
    type: "line",
    data: {
      labels: allLabels,
      datasets: [
        { label: "Historical Actual", data: histVals, borderColor: "#0f172a", borderWidth: 2.5, tension: 0.2 },
        { label: "Linear Regression Forecast", data: lrVals, borderColor: "#2563eb", borderDash: [6, 4], tension: 0.2 },
        { label: "XGBoost Forecast", data: xgbVals, borderColor: "#0f766e", borderWidth: 2.5, tension: 0.2 },
      ],
    },
    options: { responsive: true, maintainAspectRatio: false },
  });
}

// Export Forecast CSV button
document.getElementById("btn-export-forecast").addEventListener("click", () => {
  if (!latestForecasts.length) return;
  const header = "year_month,linear_regression,xgboost\n";
  const rows = latestForecasts.map((r) => `${r.year_month},${r.linear_regression},${r.xgboost}`).join("\n");
  const blob = new Blob([header + rows], { type: "text/csv;charset=utf-8;" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = `sales_forecast_${latestForecasts.length}m.csv`;
  link.click();
});

// Store × Product Deep-Dive Chart
async function loadStoreProduct() {
  const storeId = document.getElementById("sp-store").value;
  const productId = document.getElementById("sp-product").value;
  if (!storeId || !productId) return;

  const res = await fetch(`/api/store-product?store_id=${encodeURIComponent(storeId)}&product_id=${encodeURIComponent(productId)}`);
  const data = await res.json();
  if (!res.ok) return;

  document.getElementById("sp-meta").textContent =
    `${data.store_id} (${data.region}) × ${data.product_id} (${data.category}, Unit Price: ${fmtCurrency(data.unit_price, 2)}) — Avg XGBoost Prediction: ${fmtCurrency(data.avg_predicted_transaction, 2)} / transaction`;

  const trLabels = data.train_recent.map((r) => r.year_month);
  const teLabels = data.test_series.map((r) => r.year_month);
  const allLabels = [...trLabels, ...teLabels];

  const trVals = [...data.train_recent.map((r) => r.sales), ...teLabels.map(() => null)];
  const pad = trLabels.map(() => null);
  const teActual = [...pad, ...data.test_series.map((r) => r.actual)];
  const teLr = [...pad, ...data.test_series.map((r) => r.linear_regression)];
  const teXgb = [...pad, ...data.test_series.map((r) => r.xgboost)];

  destroyChart("storeProd");
  charts.storeProd = new Chart(document.getElementById("storeProductChart"), {
    type: "line",
    data: {
      labels: allLabels,
      datasets: [
        { label: "Train Avg (Recent 2 yrs)", data: trVals, borderColor: "#94a3b8", tension: 0.2 },
        { label: "Test Actual (2024–2025)", data: teActual, borderColor: "#0f172a", borderWidth: 2.5, tension: 0.2 },
        { label: "Linear Regression", data: teLr, borderColor: "#2563eb", borderDash: [5, 4], tension: 0.2 },
        { label: "XGBoost", data: teXgb, borderColor: "#0f766e", borderWidth: 2.5, tension: 0.2 },
      ],
    },
    options: { responsive: true, maintainAspectRatio: false },
  });
}

// Live What-If Simulator
async function runSimulation() {
  const storeId = document.getElementById("sim-store").value;
  const productId = document.getElementById("sim-product").value;
  if (!storeId || !productId) return;

  const res = await fetch("/api/predict-single", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      store_id: storeId,
      product_id: productId,
      month: Number(document.getElementById("sim-month").value),
      discount_pct: Number(document.getElementById("sim-discount").value),
      is_promo: Number(document.getElementById("sim-promo").value),
    }),
  });
  const data = await res.json();
  if (!res.ok) return;

  document.getElementById("sim-xgb-val").textContent = fmtCurrency(data.xgboost_prediction, 2);
  document.getElementById("sim-lr-val").textContent = fmtCurrency(data.linear_regression_prediction, 2);
  document.getElementById("sim-meta").innerHTML =
    `<strong>${data.region}</strong> • ${data.category}<br/>Base Price: ${fmtCurrency(data.unit_price, 2)} → Effective: <strong>${fmtCurrency(data.effective_price, 2)}</strong>`;
}

// Drag & Drop (plus 1-Click) Visual Explorer
function buildExplorerPills(schema) {
  const dimContainer = document.getElementById("dimension-pills");
  const measContainer = document.getElementById("measure-pills");
  dimContainer.innerHTML = "";
  measContainer.innerHTML = "";

  const dims = schema.dimensions || [];
  const measures = schema.measures || [];

  if (!dims.includes(explorerState.dimension)) explorerState.dimension = dims[0];
  if (!measures.includes(explorerState.measure)) explorerState.measure = measures[0];
  document.getElementById("selected-x").textContent = explorerState.dimension;
  document.getElementById("selected-y").textContent = explorerState.measure;

  const createPill = (field, kind) => {
    const el = document.createElement("span");
    el.className = `pill ${kind}`;
    el.textContent = field;
    el.draggable = true;
    el.title = "Drag to axis or click to select";
    el.addEventListener("dragstart", (e) => {
      e.dataTransfer.setData("text/plain", JSON.stringify({ field, kind }));
    });
    el.addEventListener("click", () => {
      if (kind === "dimension") {
        explorerState.dimension = field;
        document.getElementById("selected-x").textContent = field;
      } else {
        explorerState.measure = field;
        document.getElementById("selected-y").textContent = field;
      }
      drawExplorerChart();
    });
    return el;
  };

  dims.forEach((d) => dimContainer.appendChild(createPill(d, "dimension")));
  measures.forEach((m) => measContainer.appendChild(createPill(m, "measure")));
}

function setupDropZones() {
  document.querySelectorAll(".drop-zone").forEach((zone) => {
    zone.addEventListener("dragover", (e) => {
      e.preventDefault();
      zone.classList.add("drag-over");
    });
    zone.addEventListener("dragleave", () => zone.classList.remove("drag-over"));
    zone.addEventListener("drop", (e) => {
      e.preventDefault();
      zone.classList.remove("drag-over");
      const raw = e.dataTransfer.getData("text/plain");
      if (!raw) return;
      const { field, kind } = JSON.parse(raw);

      if (zone.dataset.accept !== kind) {
        alert(`Please drop a ${zone.dataset.accept} pill into this axis!`);
        return;
      }
      if (kind === "dimension") {
        explorerState.dimension = field;
        document.getElementById("selected-x").textContent = field;
      } else {
        explorerState.measure = field;
        document.getElementById("selected-y").textContent = field;
      }
      drawExplorerChart();
    });
  });
}

async function drawExplorerChart() {
  const agg = document.getElementById("explorer-agg").value;
  const chartType = document.getElementById("explorer-chart-type").value;

  const res = await fetch("/api/explore", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      dimension: explorerState.dimension,
      measure: explorerState.measure,
      aggregation: agg,
    }),
  });
  const data = await res.json();
  if (!res.ok) return;

  const palette = [
    "#2563eb", "#0f766e", "#7c3aed", "#d97706", "#dc2626",
    "#0891b2", "#4f46e5", "#16a34a", "#ea580c", "#db2777",
    "#0284c7", "#65a30d", "#9333ea", "#ca8a04", "#e11d48",
  ];

  destroyChart("explorer");
  charts.explorer = new Chart(document.getElementById("explorerChart"), {
    type: chartType,
    data: {
      labels: data.labels,
      datasets: [{
        label: `${agg.toUpperCase()}(${data.measure}) by ${data.dimension}`,
        data: data.values,
        backgroundColor: chartType === "line" ? "rgba(37, 99, 235, 0.15)" : palette,
        borderColor: "#2563eb",
        fill: chartType === "line",
        tension: 0.25,
      }],
    },
    options: { responsive: true, maintainAspectRatio: false },
  });
}

// CSV Upload
document.getElementById("upload-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = document.getElementById("csv-file-input").files[0];
  const btn = document.getElementById("btn-upload");

  if (!file) { showStatus("Please select a .csv file first.", "error"); return; }
  if (!file.name.toLowerCase().endsWith(".csv")) { showStatus("Only .csv files are allowed.", "error"); return; }
  if (file.size > 50 * 1024 * 1024) { showStatus("File exceeds the 50 MB limit.", "error"); return; }

  btn.disabled = true;
  showStatus(`Uploading '${file.name}' and benchmarking all 8 ML models (~15–20 seconds)...`, "info");

  try {
    const formData = new FormData();
    formData.append("file", file);
    const res = await fetch("/api/upload", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) {
      showStatus(data.error || "Upload failed.", "error");
    } else {
      showStatus(data.message, "success");
      await loadAllDashboardData();
    }
  } catch (err) {
    showStatus("Network error while uploading file.", "error");
  } finally {
    btn.disabled = false;
  }
});

// Reset Default
document.getElementById("btn-reset").addEventListener("click", async () => {
  showStatus("Resetting to default 10-year retail dataset...", "info");
  const res = await fetch("/api/reset", { method: "POST" });
  const data = await res.json();
  showStatus(data.message, "success");
  await loadAllDashboardData();
});

document.getElementById("horizon-select").addEventListener("change", loadForecast);
document.getElementById("sp-store").addEventListener("change", loadStoreProduct);
document.getElementById("sp-product").addEventListener("change", loadStoreProduct);
document.getElementById("btn-simulate").addEventListener("click", runSimulation);
document.getElementById("explorer-chart-type").addEventListener("change", drawExplorerChart);
document.getElementById("explorer-agg").addEventListener("change", drawExplorerChart);

setupDropZones();
loadAllDashboardData();